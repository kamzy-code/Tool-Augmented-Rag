import {
  BaseStore,
  type GetOperation,
  type Item,
  type ListNamespacesOperation,
  type Operation,
  type OperationResults,
  type PutOperation,
  type SearchItem,
  type SearchOperation,
} from "@langchain/langgraph-checkpoint";
import { embedText, getMemoryCollection } from "./chroma.ts";

const compositeId = (namespace: string[], key: string) => `${namespace.join("/")}::${key}`;

const itemFromMetadata = (
  namespace: string[],
  key: string,
  metadata: Record<string, unknown>,
): Item => ({
  namespace,
  key,
  value: JSON.parse(metadata.value as string),
  createdAt: new Date(metadata.createdAt as string),
  updatedAt: new Date(metadata.updatedAt as string),
});

// Chroma-backed implementation of LangGraph's BaseStore — this is the
// long-term memory the plan asks for ("langgraph memory and vector stores"):
// a LangGraph Store, semantically searchable, backed by Chroma so it
// survives across separate CLI invocations instead of living only in RAM
// (unlike the checkpointer, which is thread-scoped and process-local).
export class ChromaStore extends BaseStore {
  async batch<Op extends Operation[]>(operations: Op): Promise<OperationResults<Op>> {
    const results: unknown[] = [];

    for (const op of operations) {
      if ("key" in op && "namespace" in op && !("value" in op)) {
        results.push(await this.getOperation(op as GetOperation));
      } else if ("namespacePrefix" in op) {
        results.push(await this.searchOperation(op as SearchOperation));
      } else if ("value" in op) {
        results.push(await this.putOperation(op as PutOperation));
      } else if ("matchConditions" in op) {
        results.push(await this.listNamespacesOperation(op as ListNamespacesOperation));
      } else {
        throw new Error("Unsupported store operation");
      }
    }

    return results as OperationResults<Op>;
  }

  private async getOperation({ namespace, key }: GetOperation): Promise<Item | null> {
    const collection = await getMemoryCollection();

    const result = await collection.get({
      ids: [compositeId(namespace, key)],
      include: ["metadatas"],
    });

    const metadata = result.metadatas?.[0];
    if (!metadata) return null;

    return itemFromMetadata(namespace, key, metadata);
  }

  private async putOperation({ namespace, key, value }: PutOperation): Promise<void> {
    const collection = await getMemoryCollection();
    const id = compositeId(namespace, key);

    if (value === null) {
      await collection.delete({ ids: [id] });
      return;
    }

    const now = new Date().toISOString();
    const text = typeof value.text === "string" ? value.text : JSON.stringify(value);
    const embedding = await embedText(text);

    await collection.upsert({
      ids: [id],
      embeddings: [embedding],
      documents: [text],
      metadatas: [
        {
          namespace: namespace.join("/"),
          key,
          value: JSON.stringify(value),
          createdAt: now,
          updatedAt: now,
        },
      ],
    });
  }

  private async searchOperation({
    namespacePrefix,
    query,
    limit = 10,
    offset = 0,
  }: SearchOperation): Promise<SearchItem[]> {
    const collection = await getMemoryCollection();
    const namespaceStr = namespacePrefix.join("/");
    const where = namespaceStr ? { namespace: namespaceStr } : undefined;

    if (query) {
      const queryEmbedding = await embedText(query);
      const results = await collection.query({
        queryEmbeddings: [queryEmbedding],
        nResults: limit,
        include: ["metadatas", "distances"],
        ...(where ? { where } : {}),
      });

      const metadatas = results.metadatas[0] ?? [];
      const distances = results.distances?.[0] ?? [];

      return metadatas
        .filter((metadata): metadata is NonNullable<typeof metadata> => metadata !== null)
        .map((metadata, i) => ({
          ...itemFromMetadata(
            (metadata.namespace as string).split("/"),
            metadata.key as string,
            metadata,
          ),
          score: distances[i] ?? 0,
        }));
    }

    const result = await collection.get({
      ...(where ? { where } : {}),
      limit,
      offset,
      include: ["metadatas"],
    });

    return (result.metadatas ?? [])
      .filter((metadata): metadata is NonNullable<typeof metadata> => metadata !== null)
      .map((metadata) =>
        itemFromMetadata((metadata.namespace as string).split("/"), metadata.key as string, metadata),
      );
  }

  private async listNamespacesOperation(_op: ListNamespacesOperation): Promise<string[][]> {
    const collection = await getMemoryCollection();
    const result = await collection.get({ include: ["metadatas"], limit: 1000 });

    const namespaces = new Set<string>();
    for (const metadata of result.metadatas ?? []) {
      if (metadata?.namespace) namespaces.add(metadata.namespace as string);
    }

    return [...namespaces].map((ns) => ns.split("/"));
  }
}

let memoryStore: ChromaStore | undefined;
export const getMemoryStore = () => {
  if (!memoryStore) {
    memoryStore = new ChromaStore();
  }
  return memoryStore;
};

import fs from "fs";
import path from "path";
import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { getRagCollection, embedText, embedTexts } from "./chroma.ts";

const DATA_DIR = path.resolve("data");

export const ingestDataFolder = async () => {
  fs.mkdirSync(DATA_DIR, { recursive: true });

  const fileNames = fs
    .readdirSync(DATA_DIR, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => entry.name);

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: parseInt(process.env.CHUNK_LENGTH || "500", 10),
    chunkOverlap: 50,
  });

  const collection = await getRagCollection();

  for (const fileName of fileNames) {
    const content = fs.readFileSync(path.join(DATA_DIR, fileName), "utf-8");
    const doc = new Document({ pageContent: content, metadata: { source: fileName } });
    const chunks = await splitter.splitDocuments([doc]);

    const ids = chunks.map((_, index) => `${fileName}-${index}`);
    const embeddings = await embedTexts(chunks.map((chunk) => chunk.pageContent));

    await collection.upsert({
      ids,
      embeddings,
      documents: chunks.map((chunk) => chunk.pageContent),
      metadatas: chunks.map((_, index) => ({ source: fileName, chunk: index })),
    });
  }

  return fileNames;
};

export const searchKnowledgeBase = async (query: string, k = 4): Promise<string[]> => {
  const collection = await getRagCollection();
  const queryEmbedding = await embedText(query);

  const results = await collection.query({
    queryEmbeddings: [queryEmbedding],
    nResults: k,
    include: ["documents"],
  });

  return (results.documents[0] ?? []).filter((doc): doc is string => doc !== null);
};

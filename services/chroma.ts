import { ChromaClient, type Collection } from "chromadb";
import { InferenceClient } from "@huggingface/inference";

let chromaClient: ChromaClient | undefined;
export const getChromaClient = () => {
  if (!chromaClient) {
    chromaClient = new ChromaClient({
      host: process.env.CHROMA_DB_HOST || "localhost",
      port: parseInt(process.env.CHROMA_DB_PORT || "8000", 10),
    });
  }
  return chromaClient;
};

let ragCollection: Collection | undefined;
export const getRagCollection = async () => {
  if (!ragCollection) {
    ragCollection = await getChromaClient().getOrCreateCollection({
      name: "tag_collection",
      embeddingFunction: null,
    });
  }
  return ragCollection;
};

let memoryCollection: Collection | undefined;
export const getMemoryCollection = async () => {
  if (!memoryCollection) {
    memoryCollection = await getChromaClient().getOrCreateCollection({
      name: "conversation_memory",
      embeddingFunction: null,
    });
  }
  return memoryCollection;
};

let embeddingClient: InferenceClient | undefined;
export const getEmbeddingClient = () => {
  if (!embeddingClient) {
    embeddingClient = new InferenceClient(process.env.HF_API_KEY);
  }
  return embeddingClient;
};

const EMBED_MODEL = process.env.EMBED_MODEL_NAME || "sentence-transformers/all-MiniLM-L6-v2";

export const embedText = async (text: string): Promise<number[]> => {
  const output = await getEmbeddingClient().featureExtraction({
    model: EMBED_MODEL,
    inputs: text,
    provider: "hf-inference",
  });
  return (Array.isArray(output[0]) ? output[0] : output) as number[];
};

export const embedTexts = (texts: string[]): Promise<number[][]> =>
  Promise.all(texts.map(embedText));

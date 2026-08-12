import { AIMessage, HumanMessage, type BaseMessage } from "@langchain/core/messages";
import type { BaseStore } from "@langchain/langgraph-checkpoint";

const THREAD_ID = process.env.THREAD_ID || "default";
const namespace = ["conversation", THREAD_ID];

type Turn = { role: "human" | "ai"; content: string; turn: number };

export const loadConversationHistory = async (store: BaseStore): Promise<BaseMessage[]> => {
  const items = await store.search(namespace, { limit: 1000 });

  const turns = items
    .map((item) => item.value as Turn)
    .sort((a, b) => a.turn - b.turn);

  return turns.map((t) =>
    t.role === "human" ? new HumanMessage(t.content) : new AIMessage(t.content),
  );
};

export const saveConversationTurn = async (
  store: BaseStore,
  role: "human" | "ai",
  content: string,
  turn: number,
) => {
  const value: Turn & { text: string } = { role, content, turn, text: content };
  await store.put(namespace, `${turn}-${role}`, value);
};

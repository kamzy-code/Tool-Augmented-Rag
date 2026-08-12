import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, type BaseMessage } from "@langchain/core/messages";
import dotenv from "dotenv";
import { createAgent } from "langchain";
import { tools } from "./services/tools.ts";
import { ingestDataFolder } from "./services/rag.ts";
import { loadConversationHistory, saveConversationTurn } from "./services/conversation.ts";
import { getMemoryStore } from "./services/memory.ts";

dotenv.config();

const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY!;
const MODEL_NAME =
  process.env.MODEL_NAME || "nvidia/nemotron-3-nano-30b-a3b:free";

const llm = new ChatOpenAI({
  apiKey: OPENROUTER_API_KEY,
  model: MODEL_NAME,
  configuration: { baseURL: "https://openrouter.ai/api/v1" },
});

const contentToText = (content: unknown): string => {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((block) => (typeof block === "object" && block && "text" in block ? block.text : ""))
      .join("");
  }
  return JSON.stringify(content);
};

const printMessage = (message: BaseMessage) => {
  const role = message.type === "human" ? "User" : "Assistant";
  console.log(`${role}: ${contentToText(message.content)}`);
};

async function main() {
  const prompt = process.argv[2];
  if (!prompt) {
    console.error('Usage: node main.ts "<prompt>"');
    process.exit(1);
  }

  // await ingestDataFolder();

  const store = getMemoryStore();
  const agent = createAgent({ model: llm, tools, store });

  const history = await loadConversationHistory(store);
  const userMessage = new HumanMessage(prompt);

  const response = await agent.invoke({ messages: [...history, userMessage] });
  const finalMessage = response.messages[response.messages.length - 1]!;

  const turn = history.length;
  await saveConversationTurn(store, "human", prompt, turn);
  await saveConversationTurn(store, "ai", contentToText(finalMessage.content), turn + 1);

  console.log("=== Conversation history ===");
  [...history, userMessage].forEach(printMessage);

  console.log("\n=== Final response ===");
  printMessage(finalMessage);
}

main();

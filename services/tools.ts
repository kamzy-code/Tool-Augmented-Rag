import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { searchKnowledgeBase } from "./rag.ts";

// ------------------
// Tool Logic
// ------------------

export const getFlightSchedule = ({
  origin,
  destination,
}: {
  origin: string;
  destination: string;
}) => ({
  origin,
  destination,
  flight_time_hours: 5.5,
  price_usd: 920,
});

export const getHotelSchedule = ({ city }: { city: string }) => ({
  city,
  hotels: [
    { name: "Nairobi Serena", price_usd: 250 },
    { name: "Radisson Blu", price_usd: 200 },
  ],
});

export const convertCurrency = ({
  amount,
  from_currency,
  to_currency,
}: {
  amount: number;
  from_currency: string;
  to_currency: string;
}) => {
  const rates: Record<string, number> = { USD_NGN: 925 };
  const rateKey = `${from_currency}_${to_currency}`;
  return {
    amount_converted: amount * (rates[rateKey] ?? 0),
    currency: to_currency,
  };
};

// ------------------
// Tool Definitions
// ------------------

const flightScheduleTool = tool(getFlightSchedule, {
  name: "get_flight_schedule",
  description: "Returns flight duration and USD price between two cities",
  schema: z.object({
    origin: z.string().min(1, "Origin is required"),
    destination: z.string().min(1, "Destination is required"),
  }),
});

const hotelScheduleTool = tool(getHotelSchedule, {
  name: "get_hotel_schedule",
  description: "Get hotel options and USD pricing for a city",
  schema: z.object({
    city: z.string().min(1, "City is required"),
  }),
});

const convertCurrencyTool = tool(convertCurrency, {
  name: "convert_currency",
  description: "Convert an amount from one currency to another",
  schema: z.object({
    amount: z.number().min(0, "Amount must be greater than 0"),
    from_currency: z.string().min(1, "From currency is required"),
    to_currency: z.string().min(1, "To currency is required"),
  }),
});

const searchKnowledgeBaseTool = tool(
  async ({ query }: { query: string }) => {
    const docs = await searchKnowledgeBase(query);
    if (docs.length === 0) return "No relevant internal information found.";
    return docs.join("\n\n---\n\n");
  },
  {
    name: "search_knowledge_base",
    description:
      "Search internal documents for information not covered by the other tools",
    schema: z.object({
      query: z.string().min(1, "Query is required"),
    }),
  },
);

export const tools = [
  flightScheduleTool,
  hotelScheduleTool,
  convertCurrencyTool,
  searchKnowledgeBaseTool,
];

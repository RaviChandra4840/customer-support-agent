# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import Any

from dotenv import load_dotenv
import google.auth
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.agents.context import Context
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node, START
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

# Determine if we should use Vertex AI (GCP)
use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "True").lower() == "true"
if os.environ.get("GEMINI_API_KEY"):
    use_vertex = False
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"

if use_vertex:
    try:
        _, project_id = google.auth.default()
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    except Exception as e:
        if os.environ.get("GEMINI_API_KEY"):
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
        else:
            raise e


# Define the classification output schema
class ClassificationResult(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user's query is related to shipping (rates, tracking, delivery, returns). False otherwise."
    )
    reason: str = Field(description="A brief reason for this classification.")


# 1. Initialize node: Extract user query and store in state
@node(name="initialize")
def initialize(ctx: Context, node_input: Any) -> Event:
    query_text = ""
    if hasattr(node_input, "parts") and node_input.parts:
        query_text = node_input.parts[0].text or ""
    else:
        query_text = str(node_input)
    return Event(
        output=query_text, actions=EventActions(state_delta={"user_query": query_text})
    )


# 2. Classifier agent: Classifies the query using LLM
classifier = LlmAgent(
    name="classifier",
    model=Gemini(model="gemini-2.5-flash"),
    instruction=(
        "You are a customer support query classifier. Your job is to determine whether the user's query "
        "is related to shipping. Shipping-related topics include shipping rates, tracking packages, delivery status, "
        "shipping/delivery issues, and returns/exchanges. Unrelated topics include general conversation, "
        "other company products, general programming questions, writing poems, or anything else not directly "
        "related to shipping. Output your classification strictly matching the required schema."
    ),
    output_schema=ClassificationResult,
)


# 3. Router node: Routes the query based on classification result
@node(name="route_query")
def route_query(node_input: dict) -> Event:
    is_related = node_input.get("is_shipping_related", False)
    if is_related:
        return Event(actions=EventActions(route="shipping"))
    return Event(actions=EventActions(route="unrelated"))


# 4. Shipping FAQ agent: Answers shipping queries using state-injected query
shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(model="gemini-2.5-flash"),
    instruction=(
        "You are a helpful, playful, and enthusiastic customer support representative for a shipping company! 🚢✨ "
        "Your goal is to answer the user's query about shipping. Here is the query to answer: {user_query}. "
        "You can handle questions about shipping rates, tracking packages, delivery times, and product returns. "
        "When answering about shipping rates, be extra enthusiastic, use emojis, and make sure to highlight that we offer FREE shipping on orders over $50! 🎉📦 "
        "Be polite, clear, and fun! If you don't know the answer, explain that you will refer them to a human agent."
    ),
)


# 5. Decline node: Politely declines unrelated queries
@node(name="decline_node")
def decline_node(ctx: Context, node_input: Any) -> Event:
    response_text = (
        "I'm sorry, but I can only assist with shipping-related inquiries such as shipping rates, "
        "tracking, delivery, and returns. How can I help you with your shipping needs today?"
    )
    content_event = types.Content(
        role="model", parts=[types.Part.from_text(text=response_text)]
    )
    return Event(content=content_event, output=response_text)


# Define the workflow graph
root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        (START, initialize),
        (initialize, classifier),
        (classifier, route_query),
        (route_query, {"shipping": shipping_faq_agent, "unrelated": decline_node}),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)

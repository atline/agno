"""
Cody Chat model for Agno with MCP Support

This module provides integration with Sourcegraph's Cody AI assistant as a model
that can be used within Agno agents, with support for Model Context Protocol (MCP).
"""

import json
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from os import getenv
from typing import Any, Dict, List, Optional, Type, Union

import httpx
from pydantic import BaseModel

from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.utils.log import logger


class CodyClient:
    """Simple HTTP client for Cody API"""

    def __init__(self, api_key, base_url, timeout, verify_ssl):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/.api/llm/chat/completions"
        self.timeout = timeout
        self.verify_ssl = verify_ssl

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for API requests."""
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json; charset=utf-8",
            "Accept-Charset": "utf-8",
            "User-Agent": "Agno-Cody-Client/1.0",
            "X-Requested-With": "agno-cody-client 1.0",
        }

        if self.api_key:
            headers["Authorization"] = f"token {self.api_key}"

        return headers

    @contextmanager
    def complete(self, data):
        """
        Sync context manager that yields an open streaming response.
        Usage:
            with client.complete(data) as response:
                for line in response.iter_lines():
                    ...
        """
        headers = self._get_headers()
        with httpx.Client(headers=headers, verify=self.verify_ssl, timeout=self.timeout) as client:
            with client.stream("POST", self.url, json=data) as response:
                response.raise_for_status()
                yield response

    @asynccontextmanager
    async def complete_async(self, data):
        """
        Async context manager that yields an open streaming response.
        Usage:
            async with client.complete_async(data) as response:
                async for line in response.aiter_lines():
                    ...
        """
        headers = self._get_headers()
        async with httpx.AsyncClient(headers=headers, verify=self.verify_ssl, timeout=self.timeout) as client:
            async with client.stream("POST", self.url, json=data) as response:
                response.raise_for_status()
                yield response


@dataclass
class CodyChat(Model):
    """
    Cody Chat model for Agno with MCP Support

    Integrates with Sourcegraph's Cody AI assistant to provide code-aware responses
    with optional Model Context Protocol (MCP) support for enhanced tool integration.

    Args:
        id (str): The model ID to use (default: "anthropic::2024-10-22::claude-4-latest")
        name (str): The model name
        provider (str): The provider name
        api_key (Optional[str]): Sourcegraph API key
        base_url (Optional[str]): Base URL for Sourcegraph instance
        max_tokens (Optional[int]): Maximum tokens in response
        temperature (float): Temperature for response generation
        top_p (float): Top-p for response generation
        verify_ssl (bool): Whether to verify SSL certificates
        timeout (int): Request timeout in seconds
        request_params (Optional[Dict[str, Any]]): Additional request parameters
    """

    id: str = "anthropic::2024-10-22::claude-sonnet-4-latest"
    name: str = "CodyChat"
    provider: str = "Sourcegraph"

    # Cody-specific parameters
    api_key: Optional[str] = None
    base_url: Optional[str] = None

    # Connection parameters
    verify_ssl: bool = True
    timeout: int = 60

    # Model parameters
    max_tokens: Optional[int] = 4000  # Set to maximum allowed by API
    temperature: float = 0.7
    top_p: float = 1.0

    # Additional parameters
    request_params: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        """Initialize the model after dataclass initialization."""
        super().__post_init__()

        # Set API key from environment if not provided
        if not self.api_key:
            self.api_key = getenv("SOURCEGRAPH_ACCESS_TOKEN")
        if not self.api_key:
            raise ValueError("Sourcegraph API key is required. Set SOURCEGRAPH_ACCESS_TOKEN environment variable.")

        # Set base URL from environment if not provided
        if not self.base_url:
            self.base_url = getenv("SOURCEGRAPH_ENDPOINT", "https://sourcegraph.com")

        # Ensure base URL doesn't end with slash
        if self.base_url and self.base_url.endswith("/"):
            self.base_url = self.base_url.rstrip("/")

        if not self.base_url:
            raise ValueError("Sourcegraph endpoint is required. Set SOURCEGRAPH_ENDPOINT environment variable.")

        # Check SSL verification settings from environment
        if getenv("SOURCEGRAPH_VERIFY_SSL", "").lower() in ("false", "0", "no"):
            self.verify_ssl = False
            logger.warning("SSL verification disabled for Sourcegraph connection")

    cody_client: Optional[CodyClient] = None

    def _get_client(self) -> CodyClient:
        """
        Get the Cody client.

        Returns:
            CodyClient: The Cody client instance.
        """
        if self.cody_client:
            return self.cody_client

        self.cody_client = CodyClient(self.api_key, self.base_url, self.timeout, self.verify_ssl)
        return self.cody_client

    def _format_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Format messages for Cody API."""
        formatted_messages = []

        for message in messages:
            # Normalize content to string
            content = message.content or ""
            if isinstance(content, list):
                content = json.dumps(content)

            formatted_message: Dict[str, Any]

            if message.role == "system":
                # Convert system message to user message with prefix
                logger.debug("Converting system message to user message for Cody compatibility")
                formatted_message = {
                    "role": "user",
                    "content": f"System instruction: {content}",
                }
            elif message.role == "user":
                # Keep user messages as-is
                formatted_message = {"role": "user", "content": content}
            elif message.role == "assistant":
                # Skip if empty content and no tool calls
                if (message.content is None or message.content == "") and not (
                    hasattr(message, "tool_calls") and message.tool_calls
                ):
                    logger.debug("Skipping assistant message with empty content")
                    continue

                # Preserve tool calls
                if hasattr(message, "tool_calls") and message.tool_calls:
                    formatted_message = {
                        "role": "assistant",
                        "content": "null",
                        "tool_calls": message.tool_calls,
                    }
                else:
                    formatted_message = {
                        "role": "assistant",
                        "content": content,
                    }
            elif message.role == "tool":
                logger.debug("Converting tool message to user message for Cody compatibility")
                tool_name = getattr(message, "tool_name", None)
                tool_call_id = getattr(message, "tool_call_id", "unknown")

                formatted_message = {
                    "role": "user",
                    "content": f"Tool '{tool_name}' (ID: {tool_call_id}) returned: {content}",
                }
            else:
                # Handle any other roles by converting to user
                formatted_message = {"role": "user", "content": content}

            formatted_messages.append(formatted_message)

        return formatted_messages

    def _create_request_data(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Create request data for Cody API using the new LLM endpoint format."""
        request_data: Dict[str, Any] = {}

        request_data["model"] = self.id
        request_data["messages"] = self._format_messages(messages)

        # Add optional parameters
        if self.max_tokens:
            request_data["max_tokens"] = min(self.max_tokens, 4000)  # API max is 4000
        else:
            request_data["max_tokens"] = 4000

        if self.temperature is not None:
            request_data["temperature"] = max(0.0, min(1.0, self.temperature))

        if self.top_p is not None:
            request_data["top_p"] = self.top_p

        if tools:
            request_data["tools"] = tools
            logger.debug(f"Added {len(tools)} tools to Cody request")

        # Add tool_choice if specified and we're including tools
        if tool_choice and "tools" in request_data:
            request_data["tool_choice"] = tool_choice

        # Handle streaming parameter
        if kwargs.get("stream", False):
            request_data["stream"] = True

        # Add any additional supported parameters
        supported_params = {
            "max_tokens",
            "temperature",
            "top_p",
            "n",
            "stop",
            "stream",
            "response_format",
            "user",
        }

        for key, value in kwargs.items():
            if key in supported_params and key not in request_data:
                if key == "max_tokens" and value:
                    request_data[key] = min(value, 4000)
                else:
                    request_data[key] = value

        return request_data

    def _parse_provider_data(
        self,
        data: dict,
        accumulated_tool_calls: dict,
    ) -> str:
        if not data or "choices" not in data or not data["choices"]:
            return ""

        choice = data["choices"][0]

        msg = choice.get("message") or choice.get("delta")
        if not msg:
            return ""

        content = ""

        # Handle tool calls with accumulation
        if "tool_calls" in msg and msg["tool_calls"]:
            for tool_calls in msg["tool_calls"]:
                index = tool_calls.get("index", 0)

                # Initialize tool call if not exists
                if index not in accumulated_tool_calls:
                    accumulated_tool_calls[index] = {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    }

                # Accumulate tool call data
                if "id" in tool_calls and tool_calls["id"]:
                    accumulated_tool_calls[index]["id"] = tool_calls["id"]

                if "type" in tool_calls:
                    accumulated_tool_calls[index]["type"] = tool_calls["type"]

                if "function" in tool_calls:
                    func_delta = tool_calls["function"]
                    if "name" in func_delta and func_delta["name"]:
                        accumulated_tool_calls[index]["function"]["name"] = func_delta["name"]
                    if "arguments" in func_delta:
                        accumulated_tool_calls[index]["function"]["arguments"] += func_delta["arguments"]

        # Handle content - yield immediately for streaming
        elif "content" in msg and msg["content"]:
            content = msg["content"]

        return content

    def invoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> ModelResponse:
        """
        Synchronous non-streaming invocation of Cody.

        Args:
            messages: List of messages to send to Cody
            response_format: Response format (limited support)
            tools: Tools available to the model (including MCP tools)
            tool_choice: Tool choice preference
            **kwargs: Additional parameters

        Returns:
            ModelResponse: The complete response from Cody
        """
        data = self._create_request_data(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stream=False,
            **kwargs,
        )

        logger.debug(f"Request data: {json.dumps(data, indent=2)}")

        try:
            assistant_message.metrics.start_timer()

            with self._get_client().complete(data) as response:
                text = response.read()

            assistant_message.metrics.stop_timer()
            return self._parse_provider_response(text.decode("utf-8"))
        except Exception as e:
            raise Exception(f"Unexpected error with Cody streaming: {e}")

    def invoke_stream(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> Any:
        """
        Synchronous streaming version of invoke.

        Args:
            messages: List of messages to send to Cody
            response_format: Response format (limited support)
            tools: Tools available to the model (including MCP tools)
            tool_choice: Tool choice preference
            **kwargs: Additional parameters

        Yields:
            Tuple[str, Dict]: Streaming content deltas and accumulated tool calls from Cody
        """
        data = self._create_request_data(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stream=True,
            **kwargs,
        )

        logger.debug(f"Request data: {json.dumps(data, indent=2)}")

        try:
            assistant_message.metrics.start_timer()

            with self._get_client().complete(data) as response:
                accumulated_content = ""  # Track accumulated content
                accumulated_tool_calls: Dict[int, Dict[str, Any]] = {}  # Track tool calls by index

                for line in response.iter_lines():
                    line = line.strip()
                    if not line:
                        continue

                    # Handle Server-Sent Events format
                    if line.startswith("data: "):
                        json_str = line[6:]

                        try:
                            chunk_data = json.loads(json_str)

                            # Process the chunk
                            content_delta = self._parse_provider_data(
                                chunk_data,
                                accumulated_tool_calls,
                            )

                            if content_delta:
                                accumulated_content += content_delta
                                yield self._parse_provider_response_delta((content_delta, {}))

                        except json.JSONDecodeError as e:
                            logger.debug(f"Skipping invalid JSON: '{json_str[:100]}...' - Error: {e}")
                            continue

            if accumulated_content:
                logger.debug(f"Complete content response data: {json.dumps(accumulated_content, indent=2)}")

            # Yield final response with accumulated data if we have tool calls
            if accumulated_tool_calls:
                logger.debug(f"Complete tool choice data: {accumulated_tool_calls}")
                yield self._parse_provider_response_delta(("", accumulated_tool_calls))

            assistant_message.metrics.stop_timer()

        except Exception as e:
            raise Exception(f"Unexpected error with Cody streaming: {e}")

    async def ainvoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> ModelResponse:
        """
        Async version of invoke.

        Args:
            messages: List of messages to send to Cody
            response_format: Response format (limited support)
            tools: Tools available to the model (including MCP tools)
            tool_choice: Tool choice preference
            **kwargs: Additional parameters

        Returns:
            ModelResponse: The response from Cody
        """
        data = self._create_request_data(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stream=False,
            **kwargs,
        )

        try:
            logger.debug(f"Request data: {json.dumps(data, indent=2)}")

            assistant_message.metrics.start_timer()

            async with self._get_client().complete_async(data) as response:
                text = await response.aread()

            assistant_message.metrics.stop_timer()
            return self._parse_provider_response(text.decode("utf-8"))
        except Exception as e:
            raise Exception(f"Unexpected error with Cody: {e}")

    async def ainvoke_stream(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> Any:
        """
        Async version of invoke_stream.

        Args:
            messages: List of messages to send to Cody
            response_format: Response format (limited support)
            tools: Tools available to the model (including MCP tools)
            tool_choice: Tool choice preference
            **kwargs: Additional parameters

        Yields:
            ModelResponse: Streaming responses from Cody
        """
        data = self._create_request_data(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stream=True,
            **kwargs,
        )
        logger.debug(f"Request data: {json.dumps(data, indent=2)}")

        try:
            assistant_message.metrics.start_timer()

            async with self._get_client().complete_async(data) as response:
                accumulated_content = ""  # Track accumulated content
                accumulated_tool_calls: Dict[int, Dict[str, Any]] = {}  # Track tool calls by index

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue

                    # Handle Server-Sent Events format
                    if line.startswith("data: "):
                        json_str = line[6:]

                        try:
                            chunk_data = json.loads(json_str)

                            # Process the chunk
                            content_delta = self._parse_provider_data(
                                chunk_data,
                                accumulated_tool_calls,
                            )

                            if content_delta:
                                accumulated_content += content_delta
                                yield self._parse_provider_response_delta((content_delta, {}))

                        except json.JSONDecodeError as e:
                            logger.debug(f"Skipping invalid JSON: '{json_str[:100]}...' - Error: {e}")
                            continue

            if accumulated_content:
                logger.debug(f"Complete content response data: {json.dumps(accumulated_content, indent=2)}")

            if accumulated_tool_calls:
                logger.debug(f"Complete tool choice data: {accumulated_tool_calls}")
                yield self._parse_provider_response_delta(("", accumulated_tool_calls))

            assistant_message.metrics.stop_timer()

        except Exception as e:
            raise Exception(f"Unexpected error with Cody streaming: {e}")

    def _parse_provider_response(self, response: Any, **kwargs) -> ModelResponse:
        """Parse the response from Cody API into a ModelResponse."""
        try:
            accumulated_tool_calls: Dict[int, Dict[str, Any]] = {}  # Track tool calls by index

            content_data = json.loads(response)

            # Process the chunk
            content = self._parse_provider_data(
                content_data,
                accumulated_tool_calls,
            )
        except json.JSONDecodeError as e:
            logger.debug(f"Skipping invalid JSON: '{response}...' - Error: {e}")

        return ModelResponse(
            role="assistant",
            content=content,
            tool_calls=(list(accumulated_tool_calls.values()) if accumulated_tool_calls else []),
            provider_data={"accumulated": True},
        )

    def _parse_provider_response_delta(self, delta: Any) -> Optional[ModelResponse]:
        """Parse a streaming delta from Cody API."""
        content_delta, accumulated_tool_calls = delta

        return ModelResponse(
            role="assistant",
            content=content_delta,
            tool_calls=list(accumulated_tool_calls.values()),
            provider_data=None,
        )

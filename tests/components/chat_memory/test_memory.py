"""Tests for the main ChatMemory class facade."""

import json
import os
import tempfile
from unittest.mock import Mock, patch

import networkx as nx
import pytest

from llamabot.components.chat_memory.memory import ChatMemory
from llamabot.components.chat_memory.selectors import (
    LinearNodeSelector,
    LLMNodeSelector,
)
from llamabot.components.messages import user, assistant


def test_chat_memory_init():
    """ChatMemory accepts defaults, custom collaborators, and validates context depth."""
    # Defaults
    memory = ChatMemory()
    assert isinstance(memory.graph, nx.DiGraph)
    assert isinstance(memory.node_selector, LinearNodeSelector)
    assert memory.summarizer is None
    assert memory.context_depth == 5
    assert memory._next_node_id == 1

    # Custom collaborators
    node_selector = LLMNodeSelector(model="gpt-4o-mini")
    summarizer = Mock()
    custom = ChatMemory(
        node_selector=node_selector, summarizer=summarizer, context_depth=10
    )
    assert custom.node_selector == node_selector
    assert custom.summarizer is summarizer
    assert custom.context_depth == 10

    # Negative context depth is rejected
    with pytest.raises(ValueError, match="context_depth must be non-negative"):
        ChatMemory(context_depth=-1)


def test_chat_memory_threaded_factory():
    """ChatMemory.threaded() wires an LLMNodeSelector and summarizer."""
    memory = ChatMemory.threaded(model="gpt-4o-mini")
    assert isinstance(memory.graph, nx.DiGraph)
    assert isinstance(memory.node_selector, LLMNodeSelector)
    assert memory.node_selector.model == "gpt-4o-mini"
    assert memory.summarizer is not None
    assert memory.context_depth == 5

    custom = ChatMemory.threaded(model="gpt-4o-mini", context_depth=15)
    assert custom.node_selector.model == "gpt-4o-mini"
    assert custom.context_depth == 15


def test_chat_memory_append_linear():
    """Linear appending chains nodes and increments ids across many turns."""
    memory = ChatMemory()

    h1 = user("Hello")
    a1 = assistant("Hi there!")
    memory.append(h1)
    memory.append(a1)

    assert len(memory.graph.nodes()) == 2
    assert memory.graph.nodes[1]["node"].message == h1
    assert memory.graph.nodes[2]["node"].message == a1
    assert memory._next_node_id == 3

    # A second turn keeps chaining and incrementing node ids.
    h2 = user("How are you?")
    a2 = assistant("I'm doing well!")
    memory.append(h2)
    memory.append(a2)

    assert len(memory.graph.nodes()) == 4
    assert memory._next_node_id == 5
    assert memory.graph.has_edge(1, 2)  # H1 -> A1
    assert memory.graph.has_edge(2, 3)  # A1 -> H2
    assert memory.graph.has_edge(3, 4)  # H2 -> A2

    # Non-standard message types still chain with relationship labels.
    from llamabot.components.messages import thought, observation

    typed_memory = ChatMemory()
    msg1 = user("Question 1")
    msg2 = thought("Let me think")
    msg3 = observation("Result")
    msg4 = assistant("Answer")
    for message in (msg1, msg2, msg3, msg4):
        typed_memory.append(message)

    assert len(typed_memory.graph.nodes) == 4
    assert len(typed_memory.graph.edges) == 3
    edges = list(typed_memory.graph.edges(data=True))
    assert edges[0][2]["relationship"] == "question→response"
    assert edges[1][2]["relationship"] == "response→observation"
    assert edges[2][2]["relationship"] == "observation→response"


def test_chat_memory_append_threaded():
    """Threaded appending consults the node selector for each message."""
    node_selector = Mock()
    node_selector.select_parent.return_value = None  # Root node

    memory = ChatMemory(node_selector=node_selector)

    h1 = user("Hello")
    a1 = assistant("Hi there!")

    memory.append(h1)
    memory.append(a1)

    assert len(memory.graph.nodes()) == 2
    assert memory.graph.nodes[1]["node"].message == h1
    assert memory.graph.nodes[2]["node"].message == a1
    assert memory._next_node_id == 3

    # Should be called twice - once for each message
    assert node_selector.select_parent.call_count == 2
    node_selector.select_parent.assert_any_call(memory.graph, h1)
    node_selector.select_parent.assert_any_call(memory.graph, a1)


def test_chat_memory_threading_detection():
    """Memory picks the selector matching its construction mode."""
    assert isinstance(ChatMemory().node_selector, LinearNodeSelector)
    assert isinstance(
        ChatMemory.threaded(model="gpt-4o-mini").node_selector, LLMNodeSelector
    )


def test_chat_memory_retrieve_linear():
    """Linear retrieve returns nothing when empty and recent messages otherwise."""
    memory = ChatMemory()
    assert memory.retrieve("test query") == []

    messages = [
        user("Hello"),
        assistant("Hi there!"),
        user("How are you?"),
        assistant("I'm doing well!"),
    ]
    for message in messages:
        memory.append(message)

    result = memory.retrieve("test query", n_results=3)
    assert len(result) == 3
    # Should return newest messages last
    assert result == [messages[1], messages[2], messages[3]]


def test_chat_memory_retrieve_threaded():
    """Threaded retrieve expands semantic hits through the thread path."""
    node_selector = Mock()
    node_selector.select_parent.return_value = None

    memory = ChatMemory(node_selector=node_selector)

    h1 = user("Let's talk about Python")
    a1 = assistant("Python is great for data science")
    h2 = user("What about machine learning?")
    a2 = assistant("ML libraries include scikit-learn")

    for message in (h1, a1, h2, a2):
        memory.append(message)

    with patch(
        "llamabot.components.chat_memory.memory.semantic_search_with_context"
    ) as mock_search:
        mock_search.return_value = [a2, h2, a1]

        result = memory.retrieve("machine learning", n_results=1, context_depth=2)

        assert result == [a2, h2, a1]
        mock_search.assert_called_once_with(memory.graph, "machine learning", 1, 2)

    # A custom context depth is accepted without error.
    memory.retrieve("test", context_depth=10)


def test_chat_memory_reset():
    """Test resetting memory."""
    memory = ChatMemory()

    memory.append(user("Hello"))
    memory.append(assistant("Hi there!"))
    assert len(memory.graph.nodes()) == 2

    memory.reset()

    assert len(memory.graph.nodes()) == 0
    assert memory._next_node_id == 1


def test_chat_memory_to_mermaid():
    """Test converting memory to Mermaid diagram."""
    memory = ChatMemory()

    memory.append(user("Hello"))
    memory.append(assistant("Hi there!"))

    result = memory.to_mermaid()

    assert "graph TD" in result
    assert '1["H1: Hello"]' in result
    assert '2["A2: Hi there!"]' in result
    assert "1 --> 2" in result
    assert "style 1 fill:#a7c7e7" in result
    assert "style 2 fill:#cdb4f6" in result


def test_chat_memory_save_load():
    """Test saving and loading memory."""
    memory = ChatMemory()

    memory.append(user("Hello"))
    memory.append(assistant("Hi there!"))

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        temp_path = f.name

    try:
        memory.save(temp_path)

        loaded_memory = ChatMemory.load(temp_path)

        assert len(loaded_memory.graph.nodes()) == 2
        assert loaded_memory.graph.nodes[1]["node"].message.content == "Hello"
        assert loaded_memory.graph.nodes[2]["node"].message.content == "Hi there!"

    finally:
        os.unlink(temp_path)


def test_chat_memory_export():
    """export() supports json, jsonl, and plain text, and rejects unknown formats."""
    memory = ChatMemory()
    memory.append(user("Hello"))
    memory.append(assistant("Hi there!"))

    data = json.loads(memory.export(format="json"))
    assert "version" in data
    assert "metadata" in data
    assert "nodes" in data
    assert "edges" in data
    assert len(data["nodes"]) == 2

    lines = memory.export(format="jsonl").strip().split("\n")
    assert len(lines) == 2  # Two messages
    for line in lines:
        record = json.loads(line)
        assert "role" in record
        assert "content" in record

    plain = memory.export(format="plain_text")
    assert "Hello" in plain
    assert "Hi there!" in plain
    assert "user:" in plain.lower()
    assert "assistant:" in plain.lower()

    with pytest.raises(ValueError, match="Unsupported export format"):
        memory.export(format="invalid_format")

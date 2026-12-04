"""Turn chat messages into tokens, and back.

Chat-tuned models have role markers as special tokens:

    <|endoftext|><|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>

A base model has never seen those markers, so for it the same conversation
is written as plain text ("User: ...\\n\\nAssistant:") and generation stops
when the model starts a new "User:" turn.

Messages are dictionaries: {"role": "system" | "user" | "assistant", "content": str}.
"""

from collections.abc import Sequence

ROLES = ("system", "user", "assistant")
CHAT_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
PLAIN_LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}
PLAIN_STOP = "\n\nUser:"


def has_chat_tokens(tokenizer) -> bool:
    return all(token in getattr(tokenizer, "special_tokens", ()) for token in CHAT_TOKENS)


def validate_messages(messages) -> list[dict]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a nonempty list.")
    cleaned = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES or not isinstance(message.get("content"), str):
            raise ValueError("Each message needs a role (system, user, or assistant) and text content.")
        cleaned.append({"role": message["role"], "content": message["content"]})
    return cleaned


def encode_chat(tokenizer, messages, add_generation_prompt: bool = True) -> tuple[list[int], list[int]]:
    """Return (token IDs, mask). The mask is 1 on assistant text and its end marker.

    Training on chat data uses the mask so the model learns to write the
    assistant's replies, not to predict the user's questions.
    """
    messages = validate_messages(messages)
    ids: list[int] = []
    mask: list[int] = []

    def add(tokens, learn):
        ids.extend(tokens)
        mask.extend([1 if learn else 0] * len(tokens))

    if has_chat_tokens(tokenizer):
        end = tokenizer.special_id("<|end|>")
        add([tokenizer.end_of_text_id], False)
        for message in messages:
            learn = message["role"] == "assistant"
            add([tokenizer.special_id(f"<|{message['role']}|>")], False)
            add(tokenizer.encode(message["content"]), learn)
            add([end], learn)
        if add_generation_prompt:
            add([tokenizer.special_id("<|assistant|>")], False)
    else:
        if hasattr(tokenizer, "end_of_text_id"):
            add([tokenizer.end_of_text_id], False)
        for index, message in enumerate(messages):
            separator = "" if index == 0 else "\n\n"
            add(tokenizer.encode(f"{separator}{PLAIN_LABELS[message['role']]}:"), False)
            add(tokenizer.encode(" " + message["content"].strip()), message["role"] == "assistant")
        if add_generation_prompt:
            add(tokenizer.encode("\n\nAssistant:"), False)
    return ids, mask


def stop_ids(tokenizer) -> list[int]:
    ids = []
    if hasattr(tokenizer, "end_of_text_id"):
        ids.append(tokenizer.end_of_text_id)
    if has_chat_tokens(tokenizer):
        ids += [tokenizer.special_id(token) for token in ("<|end|>", "<|user|>", "<|system|>")]
    return ids


def clean_reply(tokenizer, text: str) -> str:
    """Cut a generated reply at the first sign of a new turn."""
    markers = ["<|endoftext|>"] + (CHAT_TOKENS if has_chat_tokens(tokenizer) else [PLAIN_STOP, "\nUser:", "\n\nSystem:"])
    for marker in markers:
        position = text.find(marker)
        if position != -1:
            text = text[:position]
    return text.strip()


def fit_messages(tokenizer, messages, max_prompt_tokens: int) -> tuple[list[dict], bool]:
    """Shorten a conversation until its prompt fits in max_prompt_tokens.

    In order: drop the oldest earlier turns, then shorten the system message
    from its end (Pike puts its most relevant passages first), then keep only
    the end of the final message. Returns (messages, truncated).
    """
    messages = validate_messages(messages)
    if max_prompt_tokens < 8:
        raise ValueError("Not enough room for a prompt; lower max_tokens.")

    def size(candidate):
        return len(encode_chat(tokenizer, candidate)[0])

    if size(messages) <= max_prompt_tokens:
        return messages, False
    system = [m for m in messages[:1] if m["role"] == "system"]
    rest = messages[len(system):]
    while len(rest) > 1 and size(system + rest) > max_prompt_tokens:
        rest = rest[1:]
    if system and size(system + rest) > max_prompt_tokens:
        overflow = size(system + rest) - max_prompt_tokens
        system_ids = tokenizer.encode(system[0]["content"])
        keep = len(system_ids) - overflow - 8
        if keep > 0:
            system = [{"role": "system", "content": tokenizer.decode(system_ids[:keep]).rstrip("�")}]
        else:
            system = []
    if size(system + rest) > max_prompt_tokens:
        last = rest[-1]
        last_ids = tokenizer.encode(last["content"])
        overflow = size(system + rest) - max_prompt_tokens
        rest = [{"role": last["role"], "content": tokenizer.decode(last_ids[overflow + 8:]).lstrip("�")}]
    while size(system + rest) > max_prompt_tokens and rest[-1]["content"]:
        ids = tokenizer.encode(rest[-1]["content"])
        rest = [{"role": rest[-1]["role"], "content": tokenizer.decode(ids[max(1, len(ids) // 10):])}]
    return system + rest, True

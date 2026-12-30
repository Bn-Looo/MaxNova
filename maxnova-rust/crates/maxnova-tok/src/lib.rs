//! MaxNova v5.0 native GGUF & Basalt tokenizer, chat template, and tool-call parser.

pub mod basalt_vocab;
pub mod bpe;
pub mod gguf;
pub mod parser;
pub mod template;

pub use basalt_vocab::{basalt_has_embedded_vision, parse_basalt_vocab, read_basalt_sections, BasaltSection};
pub use bpe::{
    ByteAlphabet, StreamingTokenDecoder, Tokenizer, DEFAULT_EOS_TOKEN_ID, DEFAULT_PAD_TOKEN_ID,
    VIDEO_PAD_TOKEN_ID, VISION_END_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_START_TOKEN_ID,
};
pub use gguf::{parse_gguf_vocab, probe_gguf_quick_meta, GgufQuickMeta, VocabData};
pub use parser::{
    extract_json_content, extract_tool_calls, split_think_content, ParsedToolCall, ThinkEvent,
    ThinkStreamSplitter,
};
pub use template::{
    build_response_format_instruction, build_tools_prompt_block, format_chat_messages_qwen,
    inject_vision_pad_blocks, is_thinking_enabled, resolve_reasoning_effort, ChatMessage,
    TemplateOptions, ToolCall, ToolFunction,
};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

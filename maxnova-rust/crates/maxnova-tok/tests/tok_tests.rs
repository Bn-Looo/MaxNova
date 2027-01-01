use maxnova_tok::{
    extract_json_content, extract_tool_calls, format_chat_messages_qwen, inject_vision_pad_blocks,
    is_thinking_enabled, resolve_reasoning_effort, split_think_content, ByteAlphabet, ChatMessage,
    StreamingTokenDecoder, TemplateOptions, ThinkEvent, ThinkStreamSplitter, Tokenizer, ToolCall,
    ToolFunction, VocabData, DEFAULT_EOS_TOKEN_ID, VISION_END_TOKEN_ID, VISION_PAD_TOKEN_ID,
    VISION_START_TOKEN_ID,
};
use serde_json::json;
use std::collections::HashSet;
use std::path::Path;

const GGUF_MODEL: &str = r"C:\AI-work\qwenox-models\Qwen4-35B-A3B-abliterated-UD-Q4_K_XL\UD-Q4_K_XL\Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf";
const BASALT_MODEL: &str = r"C:\Users\Administrator\AppData\Local\Basalt\models\Swift-Qwen4-35B-A3B-Heretic.basalt";

#[test]
fn byte_alphabet_round_trip_all_bytes() {
    let alpha = ByteAlphabet::new();
    let all: Vec<u8> = (0u8..=255u8).collect();
    let enc = alpha.encode_bytes(&all);
    let dec = alpha.decode_str(&enc);
    assert_eq!(dec, all);
}

#[test]
fn synthetic_bpe_merges_and_special_tokens() {
    let mut tokens = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "ab".to_string(),
        "abc".to_string(),
        "<|im_start|>".to_string(),
        "<|im_end|>".to_string(),
        "<think>".to_string(),
        "</think>".to_string(),
        "<|image_pad|>".to_string(),
    ];
    // Add space byte representation 'Ġ'
    tokens.push("Ġ".to_string());
    let data = VocabData {
        tokens,
        merges: vec!["a b".to_string(), "ab c".to_string()],
        token_types: vec![1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 1],
        eos_token_id: Some(6),
        ..VocabData::default()
    };
    let tok = Tokenizer::from_vocab_data(data);
    assert_eq!(tok.eos_id, 6);
    let ids = tok.encode("<|im_start|>abc<|im_end|>");
    assert_eq!(ids, vec![5, 4, 6]);
    assert_eq!(tok.decode(&ids), "abc");

    // Exclude special token <|image_pad|> -> literal chars dropped or encoded as normal
    let mut ex = HashSet::new();
    ex.insert(9);
    let ids_ex = tok.encode_with_options("<|image_pad|>", Some(&ex));
    assert!(!ids_ex.contains(&9));
}

#[test]
fn native_stop_ids_use_loaded_vocab_not_another_family() {
    let make=|tokens:Vec<&str>,eos_token_id|Tokenizer::from_vocab_data(VocabData{
        tokens:tokens.into_iter().map(str::to_owned).collect(),eos_token_id,..Default::default()
    });
    let shifted=make(vec!["word","<|endoftext|>","other","<|im_end|>"],Some(3));
    assert_eq!(shifted.verified_qwen_stop_ids().unwrap(),vec![1,3]);
    let explicit=make(vec!["word","<eos>"],Some(1));
    assert_eq!(explicit.verified_qwen_stop_ids().unwrap(),vec![1]);
    assert!(make(vec!["word","<|im_end|>"],Some(999)).verified_qwen_stop_ids().is_err());
    assert!(make(vec!["word","<|im_end|>","<|im_end|>"],None).verified_qwen_stop_ids().is_err());
    assert!(make(vec!["no verified endpoint"],None).verified_qwen_stop_ids().is_err());
    // A vocab large enough to contain Qwen4's old constant cannot turn that
    // unrelated word into an EOS merely because its index exists.
    let big=Tokenizer::from_vocab_data(VocabData{
        tokens:vec![String::from("word");248047],..Default::default()
    });
    assert!(big.verified_qwen_stop_ids().is_err());
}

#[test]
fn verified_encode_refuses_empty_or_lossy_vocab_without_fake_ids(){
    let empty=Tokenizer::from_vocab_data(VocabData::default());
    assert!(empty.encode("anything").is_empty());assert!(empty.encode_greedy("anything").is_empty());
    assert!(empty.decode_with_options(&[785,6722],false).is_empty());
    assert!(empty.encode_verified("anything").is_err());
    let t=Tokenizer::from_vocab_data(VocabData{tokens:vec!["a".into(),"b".into(),"ab".into()],
        merges:vec!["a b".into()],..Default::default()});
    assert_eq!(t.encode_verified("ab").unwrap(),vec![2]);
    assert!(t.encode_verified("abz").is_err());
    assert!(t.encode_greedy("z").is_empty());
}

#[test]
fn streaming_utf8_decoder_handles_split_chinese_and_emoji() {
    // Manually split UTF-8 bytes of "你好🚀" into single-byte tokens
    let alpha = ByteAlphabet::new();
    let bytes = "你好🚀".as_bytes();
    let tokens: Vec<String> = bytes.iter().map(|&b| alpha.encode_bytes(&[b])).collect();
    let tok = Tokenizer::from_vocab_data(VocabData {
        tokens,
        eos_token_id: Some(999),
        ..VocabData::default()
    });
    let mut dec = StreamingTokenDecoder::new(&tok);
    let mut out = String::new();
    for i in 0..bytes.len() as u32 {
        out.push_str(&dec.push(i));
    }
    out.push_str(&dec.flush());
    assert_eq!(out, "你好🚀");
}

#[test]
fn chat_template_tools_thinking_and_vision_placeholders() {
    let msgs = vec![
        ChatMessage::text("system", "You are helpful."),
        ChatMessage {
            role: "user".to_string(),
            content: json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "What is in this image?"}
            ]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: json!(""),
            tool_calls: Some(vec![ToolCall {
                id: "call_1".to_string(),
                call_type: "function".to_string(),
                function: ToolFunction {
                    name: "get_weather".to_string(),
                    arguments: json!({"city": "Beijing"}),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        },
        ChatMessage::text("tool", "{\"temp\": 22}"),
    ];
    let opts = TemplateOptions {
        tools: Some(vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })]),
        tool_choice: Some(json!("required")),
        response_format: Some(json!({"type": "json_object"})),
        inline_vision_markers: true,
        enable_thinking: false,
        qwen4_protocol: true,
        ..TemplateOptions::default()
    };
    let rendered = format_chat_messages_qwen(&msgs, &opts);
    assert!(rendered.contains("Reasoning effort is set to off."));
    assert!(rendered.contains("<tools>"));
    assert!(rendered.contains("You MUST call at least one function from <tools>."));
    assert!(rendered.contains("<|vision_start|><|image_pad|><|vision_end|>"));
    assert!(rendered.contains("<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>\n</tool_call>"));
    assert!(rendered.contains("<|im_start|>tool\n{\"temp\": 22}\n<|im_end|>\n"));
    assert!(rendered.ends_with("<|im_start|>assistant\n<think></think>"));

    // Vision pad in-place expansion preserves earlier turn positions
    let base_ids = vec![10, VISION_START_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_END_TOKEN_ID, 20, VISION_START_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_END_TOKEN_ID, 30];
    let expanded = inject_vision_pad_blocks(&base_ids, &[3, 2], None, None, None);
    assert_eq!(
        expanded,
        vec![
            10, VISION_START_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_PAD_TOKEN_ID,
            VISION_END_TOKEN_ID, 20, VISION_START_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_PAD_TOKEN_ID,
            VISION_END_TOKEN_ID, 30
        ]
    );

    assert!(!is_thinking_enabled(&json!({"enable_thinking": false})));
    assert!(!is_thinking_enabled(&json!({"reasoning_effort": "none"})));
    assert!(!is_thinking_enabled(&json!({"thinking": {"type": "disabled"}})));
    assert_eq!(resolve_reasoning_effort(&json!({"reasoning_effort": "medium"})), "low");
    assert_eq!(resolve_reasoning_effort(&json!({"reasoning_effort": "xhigh"})), "xhigh");
}

#[test]
fn think_splitter_and_tool_call_parser() {
    let (r, c) = split_think_content("<think>step 1\nstep 2</think>final answer");
    assert_eq!(r, "step 1\nstep 2");
    assert_eq!(c, "final answer");

    // Chunk-boundary split right inside <think> and </think>
    let mut sp = ThinkStreamSplitter::new();
    let mut events = Vec::new();
    for ch in ["<thi", "nk>abc", "</th", "ink>xyz"] {
        events.extend(sp.feed(ch));
    }
    events.extend(sp.flush());
    assert_eq!(
        events,
        vec![
            ThinkEvent::Reasoning("abc".to_string()),
            ThinkEvent::Content("xyz".to_string()),
        ]
    );

    // JSON tool call with duplicate/trailing comma glitch
    let (cleaned, calls) = extract_tool_calls(
        "Sure.\n<tool_call>\n{\"name\": \"calc\",, \"arguments\": {\"x\": 42,}}\n</tool_call>",
    );
    assert_eq!(cleaned, "Sure.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "calc");
    assert_eq!(calls[0].arguments_value(), json!({"x": 42}));
    assert_eq!(calls[0].to_openai_json()["type"], "function");
    assert_eq!(calls[0].to_anthropic_block()["type"], "tool_use");

    // Qwen XML tool call
    let (cleaned_xml, xml_calls) = extract_tool_calls(
        "<tool_call><function=search><parameter=q>rust</parameter><parameter=limit>5</parameter></function></tool_call>",
    );
    assert_eq!(cleaned_xml, "");
    assert_eq!(xml_calls.len(), 1);
    assert_eq!(xml_calls[0].name, "search");
    assert_eq!(xml_calls[0].arguments_value(), json!({"q": "rust", "limit": 5}));

    // JSON content cleaner
    assert_eq!(
        extract_json_content("<think>ok</think>```json\n{\"a\": 1,,}\n```"),
        "<think>ok</think>{\"a\":1}"
    );
}

#[test]
fn real_models_gguf_and_basalt_parity() {
    let cases = [
        "Hello, world!",
        "你好，世界！这是 MaxNova v5.0 纯 Rust 分词器测试。",
        "Emoji test: 🚀🔥✨🇨🇳",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "int main() { return 0; } // C++ comment",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>ok</think>done<|im_end|>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<tool_call>\n{\"name\":\"ping\",\"arguments\":{\"n\":1}}\n</tool_call>",
    ];

    let mut checked_any = false;
    if Path::new(GGUF_MODEL).is_file() {
        let tok = Tokenizer::from_model_path(GGUF_MODEL).expect("load real GGUF vocab");
        assert_eq!(tok.vocab_size(), 248320);
        assert_eq!(tok.eos_id, DEFAULT_EOS_TOKEN_ID);
        assert!(tok.has_merges(), "GGUF should contain BPE merges");
        assert_eq!(tok.token_id("<|vision_start|>"), Some(VISION_START_TOKEN_ID));
        assert_eq!(tok.token_id("<|vision_end|>"), Some(VISION_END_TOKEN_ID));
        assert_eq!(tok.token_id("<|image_pad|>"), Some(VISION_PAD_TOKEN_ID));

        for text in &cases {
            let bpe_ids = tok.encode(text);
            assert!(!bpe_ids.is_empty(), "empty BPE ids for {}", text);
            let bpe_dec = tok.decode_with_options(&bpe_ids, false);
            assert_eq!(bpe_dec, *text, "BPE round-trip mismatch on GGUF for {:?}", text);

            let greedy_ids = tok.encode_greedy(text);
            assert!(!greedy_ids.is_empty(), "empty greedy ids for {}", text);
            let greedy_dec = tok.decode_with_options(&greedy_ids, false);
            assert_eq!(greedy_dec, *text, "greedy round-trip mismatch on GGUF for {:?}", text);
        }
        checked_any = true;
    }

    if Path::new(BASALT_MODEL).is_file() {
        let tok = Tokenizer::from_model_path(BASALT_MODEL).expect("load real BASALT vocab");
        assert_eq!(tok.vocab_size(), 248320);
        assert_eq!(tok.eos_id, DEFAULT_EOS_TOKEN_ID);
        assert!(tok.has_merges(), "BASALT should contain merges.txt");

        for text in &cases {
            let bpe_ids = tok.encode(text);
            assert!(!bpe_ids.is_empty());
            assert_eq!(tok.decode_with_options(&bpe_ids, false), *text);

            let greedy_ids = tok.encode_greedy(text);
            assert!(!greedy_ids.is_empty());
            assert_eq!(tok.decode_with_options(&greedy_ids, false), *text);
        }
        checked_any = true;
    }

    assert!(checked_any, "Expected at least one local Qwen4 model file for real-model parity test");
}

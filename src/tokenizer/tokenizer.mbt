// The GPT-2-style byte-level BPE tokenizer for GGUF models.
//
// Loading consumes a `GgufFile` parsed with `parse_materializing_metadata`
// (the vocabulary arrays are tens of thousands of entries and are folded into
// summaries by the default parse). Encoding runs the SmolLM2 pre-tokenizer and
// then BPE per piece; decoding reverses byte-encodes and concatenates.
//
// Special tokens (CONTROL type in `tokenizer.ggml.token_type`) are matched by
// exact string scan before BPE, so `<|im_start|>` in the input encodes to one
// id instead of being split into characters.

///|
/// Special-token id slots a model can reference.
#derive(Debug, Eq)
pub(all) struct SpecialIds {
  bos : Int32
  eos : Int32
  unk : Int32
  pad : Int32
}

///|
/// A loaded GPT-2 BPE tokenizer.
#derive(Debug)
pub(all) struct Tokenizer {
  vocab : Array[String]
  /// token string -> id, for the final BPE lookup.
  token_ids : Map[String, Int32]
  /// Special-token strings mapped to ids, scanned before BPE.
  specials : Array[(String, Int32)]
  merges : MergeTable
  /// Which pre-tokenizer to run, from `tokenizer.ggml.pre`.
  pre : Pretokenizer
  ids : SpecialIds
  add_bos : Bool
  add_eos : Bool
}

///|
/// Tokenizer construction and load errors.
#derive(Eq, Debug)
pub(all) suberror TokenizerError {
  /// `tokenizer.ggml.model` was present but not a supported value.
  UnsupportedModel(model~ : String)
  /// `tokenizer.ggml.pre` named a pre-tokenizer this build does not implement.
  UnsupportedPretokenizer(pre~ : String)
  /// A required GGUF metadata key was missing.
  MissingKey(key~ : String)
  /// A key was present with an unexpected value type.
  WrongType(key~ : String, expected~ : String)
  /// The tokens array is empty.
  EmptyVocab
  /// A vocab entry is empty, which would make decode ambiguous.
  EmptyToken(index~ : Int32)
  /// The merges array references tokens absent from the vocab.
  MergeNotInVocab(index~ : Int32, token~ : String)
  /// A token id is outside the loaded vocabulary.
  InvalidTokenId(id~ : Int32)
  /// A vocabulary token contains a character outside the GPT-2 byte mapping,
  /// so decoding it would silently drop bytes.
  InvalidTokenBytes(index~ : Int32, codepoint~ : Int32)
  /// Decoded bytes are not valid UTF-8 at `offset`.
  MalformedUtf8(offset~ : Int32)
  /// The token stream ended in the middle of a UTF-8 sequence.
  IncompleteUtf8(pending~ : Int32)
}

///|
pub fn TokenizerError::message(self : TokenizerError) -> String {
  tk_err_string(self)
}

///|
fn tk_err_string(e : TokenizerError) -> String {
  match e {
    UnsupportedModel(model~) =>
      "unsupported tokenizer.ggml.model \"\{model}\" (this build implements gpt2)"
    UnsupportedPretokenizer(pre~) =>
      "unsupported tokenizer.ggml.pre \"\{pre}\" (this build implements smollm and qwen2)"
    MissingKey(key~) => "missing GGUF metadata key \"\{key}\""
    WrongType(key~, expected~) =>
      "metadata key \"\{key}\" has an unexpected type, expected \{expected}"
    EmptyVocab => "tokenizer.ggml.tokens is empty"
    EmptyToken(index~) => "tokenizer.ggml.tokens[\{index}] is empty"
    MergeNotInVocab(index~, token~) =>
      "merges[\{index}] references token \"\{token}\" not present in the vocab"
    InvalidTokenId(id~) => "token id \{id} is outside the vocabulary"
    InvalidTokenBytes(index~, codepoint~) =>
      "token \{index} contains code point U+\{codepoint.to_string()} outside the GPT-2 byte mapping"
    MalformedUtf8(offset~) =>
      "token stream is not valid UTF-8 at byte \{offset}"
    IncompleteUtf8(pending~) =>
      "token stream ends with \{pending} byte(s) of an incomplete UTF-8 sequence"
  }
}

///|
pub impl Show for TokenizerError with fn to_string(self : TokenizerError) {
  tk_err_string(self)
}

///|
/// Extract a string metadata value or fail with a named error.
fn get_string(
  f : @gguf.GgufFile,
  key : String,
) -> Result[String, TokenizerError] {
  match f.get_string(key) {
    Some(s) => Ok(s)
    None => Err(MissingKey(key~))
  }
}

///|
/// Extract an optional integer metadata value, with a default.
fn get_int_or(f : @gguf.GgufFile, key : String, default : Int32) -> Int32 {
  match f.get_int(key) {
    Some(v) => v.to_int()
    None => default
  }
}

///|
/// Extract a materialized string-array metadata value.
fn get_string_array(
  f : @gguf.GgufFile,
  key : String,
) -> Result[Array[String], TokenizerError] {
  match f.get(key) {
    None => Err(MissingKey(key~))
    Some(@gguf.Array(@gguf.Materialized(elems))) => {
      let out : Array[String] = []
      for e in elems {
        match e {
          @gguf.Str(s) => out.push(s)
          _ => return Err(WrongType(key~, expected="string array"))
        }
      }
      Ok(out)
    }
    Some(_) =>
      Err(
        WrongType(
          key~,
          expected="string array (was the file parsed with parse_materializing_metadata?)",
        ),
      )
  }
}

///|
/// Load a tokenizer from a parsed GGUF file.
///
/// Requires `parse_materializing_metadata`: the default `parse` folds vocab-
/// sized arrays into summaries and this function reports that as a
/// `WrongType` error rather than silently producing a tokenizer that cannot
/// encode.
pub fn load(f : @gguf.GgufFile) -> Result[Tokenizer, TokenizerError] {
  let model = match get_string(f, "tokenizer.ggml.model") {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  if model != "gpt2" {
    return Err(UnsupportedModel(model~))
  }
  // `tokenizer.ggml.pre` names the pre-tokenizer. Files predating the key use
  // the plain GPT-2 rule, which this build's SmolLM2 scanner also implements;
  // SmolLM2 files declare "smollm" explicitly. An unknown value is an error:
  // falling back would silently mis-tokenize every number.
  let pre = match f.get("tokenizer.ggml.pre") {
    // Absent key: the pre-key era, where the GPT-2 rule was the only one.
    None => Smollm
    Some(v) =>
      match v {
        @gguf.Str(p) =>
          match p {
            "smollm" | "gpt2" => Smollm
            "qwen2" => Qwen2
            _ => return Err(UnsupportedPretokenizer(pre=p))
          }
        // Present but not a string: never silently treat it as absent.
        _ => return Err(UnsupportedPretokenizer(pre="<non-string>"))
      }
  }
  let vocab = match get_string_array(f, "tokenizer.ggml.tokens") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let merges_raw = match get_string_array(f, "tokenizer.ggml.merges") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if vocab.length() == 0 {
    return Err(EmptyVocab)
  }
  let token_ids : Map[String, Int32] = Map([])
  for i, t in vocab {
    token_ids[t] = i
  }
  let bos = get_int_or(f, "tokenizer.ggml.bos_token_id", -1)
  let eos = get_int_or(f, "tokenizer.ggml.eos_token_id", -1)
  let unk = get_int_or(f, "tokenizer.ggml.unknown_token_id", 0)
  let pad = get_int_or(f, "tokenizer.ggml.padding_token_id", eos)
  let add_bos = match f.get("tokenizer.ggml.add_bos_token") {
    Some(@gguf.Bool(b)) => b
    _ => false
  }
  let add_eos = match f.get("tokenizer.ggml.add_eos_token") {
    Some(@gguf.Bool(b)) => b
    _ => false
  }
  // Special tokens: every CONTROL-type entry in token_type. token_type is
  // optional in the format; without it, fall back to treating nothing as
  // special, which still round-trips plain text.
  let specials : Array[(String, Int32)] = []
  match f.get("tokenizer.ggml.token_type") {
    Some(@gguf.Array(@gguf.Materialized(elems))) =>
      for i, e in elems {
        let is_control = match e {
          @gguf.I32(t) => t == 3
          _ => false
        }
        if is_control && i < vocab.length() {
          specials.push((vocab[i], i))
        }
      }
    _ => ()
  }
  let merges = MergeTable::new(merges_raw)
  Ok({
    vocab,
    token_ids,
    specials,
    merges,
    pre,
    ids: { bos, eos, unk, pad, },
    add_bos,
    add_eos,
  })
}

///|
/// The tokenizer's special-token id slots.
pub fn Tokenizer::special_ids(self : Tokenizer) -> SpecialIds {
  self.ids
}

///|
/// Vocabulary size (= number of rows in the embedding table).
pub fn Tokenizer::vocab_size(self : Tokenizer) -> Int32 {
  self.vocab.length()
}

///|
/// Whether `id` is the EOS token.
pub fn Tokenizer::is_eos(self : Tokenizer, id : Int32) -> Bool {
  id == self.ids.eos
}

///|
/// The token string for an id, if in range.
pub fn Tokenizer::token_text(self : Tokenizer, id : Int32) -> String? {
  if id >= 0 && id < self.vocab.length() {
    Some(self.vocab[id])
  } else {
    None
  }
}

///|
/// Encode a raw UTF-8 string to token ids.
///
/// Special tokens present in the input are emitted as single ids; everything
/// else goes through pre-tokenization and BPE. Unknown pieces map to the
/// unknown id. `add_bos`/`add_eos` are honored per the GGUF metadata.
pub fn Tokenizer::encode(self : Tokenizer, text : String) -> Array[Int32] {
  let out : Array[Int32] = []
  // Scan for special tokens first: longest match at each position. Specials
  // are plain ASCII sequences like <|im_start|>, scanned on the raw text.
  let mut pos = 0
  let mut plain_start = 0
  let text_len = text.length()
  while pos < text_len {
    let mut matched = false
    for entry in self.specials {
      let (sp, sp_id) = entry
      if text[pos:].has_prefix(sp) {
        if pos > plain_start {
          self.encode_plain(text[plain_start:pos].to_owned(), out)
        }
        out.push(sp_id)
        pos = pos + sp.length()
        plain_start = pos
        matched = true
        break
      }
    }
    if !matched {
      // Advance by one character (not one code unit).
      pos = pos + char_advance(text, pos)
    }
  }
  if plain_start < text_len {
    self.encode_plain(text[plain_start:].to_owned(), out)
  }
  if self.add_bos && self.ids.bos >= 0 {
    out.insert(0, self.ids.bos)
  }
  if self.add_eos && self.ids.eos >= 0 {
    out.push(self.ids.eos)
  }
  out
}

///|
/// Encode one special-free span of text through pre-tokenizer + BPE.
fn Tokenizer::encode_plain(
  self : Tokenizer,
  span : String,
  out : Array[Int32],
) -> Unit {
  // The reference pre-tokenizer splits the RAW text (Unicode classes apply to
  // real characters), then byte-encodes each piece. Splitting after byte
  // encoding is wrong: encoded stand-ins like U+00BD (byte 0xBD) are Unicode
  // numbers in their own right and would be split off, which the reference
  // never does.
  let pieces = pretokenize(self.pre, span)
  for piece in pieces {
    let piece_bytes = @utf8.encode(piece[:])
    let encoded = bytes_to_gpt2_string(piece_bytes)
    for part in bpe_merge(self.merges, encoded) {
      match self.token_ids.get(part) {
        Some(id) => out.push(id)
        None => out.push(self.ids.unk)
      }
    }
  }
}

///|
/// Number of code units to advance to skip one character at `pos`.
fn char_advance(text : String, pos : Int32) -> Int32 {
  // A char is 1 code unit unless it is a surrogate pair (astral plane), which
  // takes 2.
  let unit = text[pos].to_int()
  if unit >= 0xD800 && unit <= 0xDBFF && pos + 1 < text.length() {
    let next = text[pos + 1].to_int()
    if next >= 0xDC00 && next <= 0xDFFF {
      return 2
    }
  }
  1
}

///|
/// Decode token ids back to text.
///
/// Ids out of range decode as empty (and are skipped) rather than raising: a
/// sampled stream is occasionally mid-update and callers want best-effort text.
pub fn Tokenizer::decode(self : Tokenizer, tokens : Array[Int32]) -> String {
  let mut bytes : FixedArray[Byte] = FixedArray::make(
    tokens.length() * 16 + 16,
    b'\x00',
  )
  let mut n = 0
  for id in tokens {
    if id >= 0 && id < self.vocab.length() {
      let t = self.vocab[id]
      // Every token occupies at most one byte per character in its GPT-2 form.
      let cap = t.length() + 1
      let buf : FixedArray[Byte] = FixedArray::make(cap, b'\x00')
      let written = gpt2_string_to_bytes(t, buf)
      for k = 0; k < written; k = k + 1 {
        if n >= bytes.length() {
          // Grow: reallocation path for pathological sequences.
          let bigger : FixedArray[Byte] = FixedArray::make(
            bytes.length() * 2,
            b'\x00',
          )
          for j = 0; j < n; j = j + 1 {
            bigger[j] = bytes[j]
          }
          bytes = bigger
        }
        bytes[n] = buf[k]
        n = n + 1
      }
    }
  }
  let out_bytes = Bytes::from_array(bytes[:n])
  @utf8.decode_lossy(out_bytes.exact_view())
}

///|
/// Raw bytes represented by one token id.
///
/// Unlike `decode`, this reports an out-of-range id or a vocabulary character
/// outside the GPT-2 byte mapping instead of skipping it: either one means the
/// token stream would be silently corrupted.
fn Tokenizer::token_bytes(
  self : Tokenizer,
  id : Int32,
) -> Result[Array[Byte], TokenizerError] {
  if id < 0 || id >= self.vocab.length() {
    return Err(InvalidTokenId(id~))
  }
  let out : Array[Byte] = []
  for ch in self.vocab[id] {
    let b = codepoint_to_byte(ch.to_int())
    if b < 0 {
      return Err(InvalidTokenBytes(index=id, codepoint=ch.to_int()))
    }
    out.push(b.to_byte())
  }
  Ok(out)
}

///|
/// Length of the UTF-8 sequence introduced by `b`, or 0 when `b` cannot start
/// one.
fn utf8_sequence_length(b : Int32) -> Int32 {
  if b < 0x80 {
    1
  } else if b >= 0xC2 && b <= 0xDF {
    2
  } else if b >= 0xE0 && b <= 0xEF {
    3
  } else if b >= 0xF0 && b <= 0xF4 {
    4
  } else {
    0
  }
}

///|
fn is_utf8_continuation(b : Int32) -> Bool {
  b >= 0x80 && b <= 0xBF
}

///|
/// Byte offset where the complete UTF-8 prefix ends.
///
/// Bytes after that offset are an incomplete trailing sequence: a multi-byte
/// character may continue in the next token, so they are buffered, not an
/// error. A byte that cannot start a sequence, or a bad continuation byte, is
/// reported because no later token can repair it.
fn complete_utf8_prefix(bytes : Array[Byte]) -> Result[Int32, TokenizerError] {
  let mut pos = 0
  let n = bytes.length()
  while pos < n {
    let b = bytes[pos].to_int()
    let need = utf8_sequence_length(b)
    if need == 0 {
      return Err(MalformedUtf8(offset=pos))
    }
    if pos + need > n {
      break
    }
    if need >= 2 {
      let b1 = bytes[pos + 1].to_int()
      if !is_utf8_continuation(b1) {
        return Err(MalformedUtf8(offset=pos + 1))
      }
      // Reject overlong forms, surrogates and values above U+10FFFF at the
      // constrained second byte.
      if (b == 0xE0 && b1 < 0xA0) ||
        (b == 0xED && b1 > 0x9F) ||
        (b == 0xF0 && b1 < 0x90) ||
        (b == 0xF4 && b1 > 0x8F) {
        return Err(MalformedUtf8(offset=pos + 1))
      }
      for k = 2; k < need; k = k + 1 {
        if !is_utf8_continuation(bytes[pos + k].to_int()) {
          return Err(MalformedUtf8(offset=pos + k))
        }
      }
    }
    pos = pos + need
  }
  Ok(pos)
}

///|
fn strict_decode_bytes(bytes : Array[Byte]) -> Result[String, TokenizerError] {
  let raw = Bytes::from_array(bytes)
  Ok(@utf8.decode(raw.exact_view())) catch {
    _ => Err(MalformedUtf8(offset=0))
  }
}

///|
fn Tokenizer::decode_bytes(
  self : Tokenizer,
  tokens : Array[Int32],
) -> Result[Array[Byte], TokenizerError] {
  let bytes : Array[Byte] = []
  for id in tokens {
    let piece = match self.token_bytes(id) {
      Ok(p) => p
      Err(e) => return Err(e)
    }
    for b in piece {
      bytes.push(b)
    }
  }
  Ok(bytes)
}

///|
/// Decode token ids to text, failing instead of substituting U+FFFD.
///
/// Use this wherever the answer is stored or returned to another program: a
/// lossy decode hides a corrupt token stream behind replacement characters.
pub fn Tokenizer::decode_strict(
  self : Tokenizer,
  tokens : Array[Int32],
) -> Result[String, TokenizerError] {
  let bytes = match self.decode_bytes(tokens) {
    Ok(b) => b
    Err(e) => return Err(e)
  }
  let complete = match complete_utf8_prefix(bytes) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  if complete != bytes.length() {
    return Err(IncompleteUtf8(pending=bytes.length() - complete))
  }
  strict_decode_bytes(bytes)
}

///|
/// Decode the longest complete UTF-8 prefix, for display while generation is
/// still running.
///
/// An incomplete trailing character is expected mid-stream and is dropped;
/// malformed bytes and invalid ids still fail.
pub fn Tokenizer::decode_prefix(
  self : Tokenizer,
  tokens : Array[Int32],
) -> Result[String, TokenizerError] {
  let bytes = match self.decode_bytes(tokens) {
    Ok(b) => b
    Err(e) => return Err(e)
  }
  let complete = match complete_utf8_prefix(bytes) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  let head : Array[Byte] = []
  for i = 0; i < complete; i = i + 1 {
    head.push(bytes[i])
  }
  strict_decode_bytes(head)
}

///|
/// Incremental decoder that keeps an incomplete trailing UTF-8 sequence until
/// the next token completes it.
///
/// `push` returns only complete characters, so a caller can print each return
/// value immediately without ever emitting U+FFFD for a character split across
/// tokens. `finish` reports a stream that ends mid-sequence.
pub(all) struct DecodeStream {
  tokenizer : Tokenizer
  pending : Array[Byte]
}

///|
pub fn Tokenizer::stream_decoder(self : Tokenizer) -> DecodeStream {
  { tokenizer: self, pending: [], }
}

///|
pub fn DecodeStream::push(
  self : DecodeStream,
  id : Int32,
) -> Result[String, TokenizerError] {
  let piece = match self.tokenizer.token_bytes(id) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  for b in piece {
    self.pending.push(b)
  }
  let complete = match complete_utf8_prefix(self.pending) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  if complete == 0 {
    return Ok("")
  }
  let head : Array[Byte] = []
  for i = 0; i < complete; i = i + 1 {
    head.push(self.pending[i])
  }
  let text = match strict_decode_bytes(head) {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  let rest : Array[Byte] = []
  for i = complete; i < self.pending.length(); i = i + 1 {
    rest.push(self.pending[i])
  }
  self.pending.clear()
  for b in rest {
    self.pending.push(b)
  }
  Ok(text)
}

///|
/// Assert the stream ended on a character boundary.
pub fn DecodeStream::finish(
  self : DecodeStream,
) -> Result[Unit, TokenizerError] {
  if self.pending.length() == 0 {
    Ok(())
  } else {
    Err(IncompleteUtf8(pending=self.pending.length()))
  }
}

///|
pub extend SpecialIds with @debug.Debug::{to_repr}

///|
pub extend SpecialIds with Eq::{not_equal, equal}

///|
pub extend Tokenizer with @debug.Debug::{to_repr}

///|
pub extend TokenizerError with Eq::{not_equal, equal}

///|
pub extend TokenizerError with @debug.Debug::{to_repr}

///|
pub extend TokenizerError with Show::{to_string, output}

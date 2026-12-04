// Streaming decode: a UTF-8 character may span two byte-level BPE tokens.
// Decoding each token on its own replaces the split character with U+FFFD;
// these tests pin the buffering behavior and the strict error paths.

///|
test "stream decoder reassembles characters split across tokens" {
  let tk = golden_tokenizer()
  for text in ["你好，世界", "emoji: 😀 🚀 💩 café naïve résumé"] {
    let ids = tk.encode(text)
    let stream = tk.stream_decoder()
    let sb = StringBuilder()
    for id in ids {
      let piece = match stream.push(id) {
        Ok(p) => p
        Err(e) => fail(e.message())
      }
      if piece.contains("\u{FFFD}") {
        fail("stream emitted U+FFFD for \{@gguf.quote_short(text)}")
      }
      sb.write_string(piece)
    }
    match stream.finish() {
      Ok(_) => ()
      Err(e) => fail(e.message())
    }
    assert_eq(sb.to_string(), text)
    let strict = match tk.decode_strict(ids) {
      Ok(t) => t
      Err(e) => fail(e.message())
    }
    assert_eq(strict, text)
  }
}

///|
test "strict decode rejects ids outside the vocabulary" {
  let tk = golden_tokenizer()
  match tk.decode_strict([tk.vocab_size()]) {
    Ok(_) => fail("expected InvalidTokenId")
    Err(InvalidTokenId(id~)) => assert_eq(id, tk.vocab_size())
    Err(e) => fail(e.message())
  }
}

///|
test "strict decode rejects a token outside the GPT-2 byte mapping" {
  let tk = golden_tokenizer()
  tk.vocab.push("\u{1F600}")
  let id = tk.vocab.length() - 1
  match tk.decode_strict([id]) {
    Ok(_) => fail("expected InvalidTokenBytes")
    Err(InvalidTokenBytes(index~, codepoint~)) => {
      assert_eq(index, id)
      assert_eq(codepoint, 0x1F600)
    }
    Err(e) => fail(e.message())
  }
}

///|
test "strict decode reports an incomplete trailing sequence" {
  let tk = golden_tokenizer()
  tk.vocab.push(@tokenizer.bytes_to_gpt2_string(b"\xE4"))
  let id = tk.vocab.length() - 1
  let stream = tk.stream_decoder()
  match stream.push(id) {
    Ok(piece) => assert_eq(piece, "")
    Err(e) => fail(e.message())
  }
  match stream.finish() {
    Ok(_) => fail("expected IncompleteUtf8")
    Err(IncompleteUtf8(pending~)) => assert_eq(pending, 1)
    Err(e) => fail(e.message())
  }
  match tk.decode_strict([id]) {
    Ok(_) => fail("expected IncompleteUtf8")
    Err(IncompleteUtf8(pending~)) => assert_eq(pending, 1)
    Err(e) => fail(e.message())
  }
}

///|
test "prefix decode drops only the incomplete tail" {
  let tk = golden_tokenizer()
  tk.vocab.push(@tokenizer.bytes_to_gpt2_string(b"A\xE4\xB8"))
  let id = tk.vocab.length() - 1
  let prefix = match tk.decode_prefix([id]) {
    Ok(text) => text
    Err(e) => fail(e.message())
  }
  assert_eq(prefix, "A")
  // The same stream must still fail when completeness is required.
  match tk.decode_strict([id]) {
    Ok(_) => fail("expected IncompleteUtf8")
    Err(IncompleteUtf8(pending~)) => assert_eq(pending, 2)
    Err(e) => fail(e.message())
  }
}

///|
test "strict decode reports a malformed continuation byte" {
  let tk = golden_tokenizer()
  tk.vocab.push(@tokenizer.bytes_to_gpt2_string(b"\xE4\x28\x80"))
  let id = tk.vocab.length() - 1
  match tk.decode_strict([id]) {
    Ok(_) => fail("expected MalformedUtf8")
    Err(MalformedUtf8(offset~)) => assert_eq(offset, 1)
    Err(e) => fail(e.message())
  }
}

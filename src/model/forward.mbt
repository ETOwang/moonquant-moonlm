// The decoder forward pass: RMSNorm, RoPE, grouped-query attention, SwiGLU.
//
// Layout and arithmetic follow llama.cpp's llama-graph.cpp for the
// `LLM_ARCH_LLAMA` family, which is what a GGUF declaring
// `general.architecture = "llama"` means (SmolLM2 ships as "llama").
//
// Two conventions are easy to get wrong and are called out where they are used:
//
//  1. RoPE has two pairings and the model file decides which one applies.
//     NORMAL rotates adjacent pairs (`[cscscscs]`, llama / SmolLM2); NEOX
//     rotates `(x[i], x[i + n_rot/2])` (`[ccccssss]`, Qwen2). The variant is
//     read from GGUF by `ModelConfig::from_gguf`, never assumed.
//  2. Attention logits are scaled by `1/sqrt(head_dim)` before the softmax.
//
// Weights stay quantized; only activations are floats.

///|
/// Everything the forward pass needs for one token: the weights and the
/// recurrent state.
#derive(Debug)
pub(all) struct Model {
  config : ModelConfig
  /// Token embedding, [n_embd, vocab_size]: row `id` is the embedding.
  token_embd : Matrix
  /// Per-layer weights, in block order.
  layers : Array[LayerWeights]
  /// Final RMSNorm gain.
  output_norm : Vector
  /// LM head, [n_embd, vocab_size]. Equals `token_embd` when the file omits
  /// `output.weight` (tied embeddings).
  output : Matrix
  cache : KVCache
  /// Scratch buffers, allocated once and reused for every token.
  scratch : Scratch
}

///|
/// The weights of one transformer block.
///
/// `bq`/`bk`/`bv` are the optional Q/K/V projection biases. llama-family files
/// omit them; Qwen2 ships one per projection, and skipping them would leave the
/// outputs plausible but wrong. They are loaded from the f32 tensors, never
/// folded into the quantized weights (which would require re-quantizing).
#derive(Debug)
pub(all) struct LayerWeights {
  attn_norm : Vector
  wq : Matrix
  wk : Matrix
  wv : Matrix
  wo : Matrix
  bq : Vector?
  bk : Vector?
  bv : Vector?
  ffn_norm : Vector
  w_gate : Matrix
  w_up : Matrix
  w_down : Matrix
}

///|
/// Growable KV cache: [n_layer][n_head_kv][capacity][head_dim].
///
/// `capacity` is what is currently allocated and `limit` is the model's context
/// length, which growth never exceeds. Sizing the allocation to `limit` up front
/// costs 2 * n_layer * n_head_kv * limit * head_dim * 4 bytes — about 360 MB for
/// an 8192-position SmolLM2 — for a session that typically uses a few hundred
/// positions. Starting at a working capacity and doubling on demand keeps the
/// common case at tens of megabytes while still reaching the full context
/// length when a long prompt needs it.
///
/// The position dimension is the third one, so growth re-lays out every
/// (layer, head) block rather than extending in place; `grow_to` rebuilds both
/// arrays and copies the live region across.
#derive(Debug)
pub(all) struct KVCache {
  n_layer : Int32
  n_head_kv : Int32
  head_dim : Int32
  /// Allocated positions; always <= `limit`.
  mut capacity : Int32
  /// Hard cap from the model's context length. Growth stops here.
  limit : Int32
  /// Flattened as ((layer * n_head_kv + head) * capacity + pos) * head_dim + d.
  mut k : FixedArray[Float]
  mut v : FixedArray[Float]
  /// Number of positions written so far.
  mut len : Int32
}

///|
/// Positions allocated before any growth.
///
/// Large enough that an interactive turn never triggers a copy, small enough
/// that the allocation is a rounding error next to the weights: 512 positions
/// is about 24 MB for SmolLM2, against 360 MB for the full context.
pub let kv_initial_capacity : Int32 = 512

///|
/// Create a zeroed KV cache.
///
/// Allocates `min(kv_initial_capacity, limit)` positions, where `limit` is the
/// model's context length and the ceiling that growth respects.
pub fn KVCache::new(
  n_layer : Int32,
  n_head_kv : Int32,
  head_dim : Int32,
  limit : Int32,
) -> KVCache {
  let capacity = if limit < kv_initial_capacity {
    limit
  } else {
    kv_initial_capacity
  }
  let n = n_layer * n_head_kv * capacity * head_dim
  {
    n_layer,
    n_head_kv,
    head_dim,
    capacity,
    limit,
    k: FixedArray::make(n, 0.0),
    v: FixedArray::make(n, 0.0),
    len: 0,
  }
}

///|
/// Total floats held across both cache arrays, for reporting.
pub fn KVCache::scalar_count(self : KVCache) -> Int32 {
  self.k.length() + self.v.length()
}

///|
/// Re-layout the cache so it can address `new_capacity` positions.
///
/// Copies the live region for every (layer, head) block into the new arrays.
/// `new_capacity` is clamped to `[capacity, limit]`: this is grow-only, and it
/// refuses to exceed what the model can address.
///
/// Returns the capacity in effect afterwards.
pub fn KVCache::grow_to(self : KVCache, new_capacity : Int32) -> Int32 {
  let target = if new_capacity > self.limit {
    self.limit
  } else if new_capacity < self.capacity {
    self.capacity
  } else {
    new_capacity
  }
  if target <= self.capacity {
    return self.capacity
  }
  let hd = self.head_dim
  let old_cap = self.capacity
  let blocks = self.n_layer * self.n_head_kv
  // Only the positions actually written need moving; the rest of the new
  // arrays is already zero.
  let span = self.len * hd
  let new_k : FixedArray[Float] = FixedArray::make(blocks * target * hd, 0.0)
  let new_v : FixedArray[Float] = FixedArray::make(blocks * target * hd, 0.0)
  for b = 0; b < blocks; b = b + 1 {
    let old_base = b * old_cap * hd
    let new_base = b * target * hd
    for i = 0; i < span; i = i + 1 {
      new_k[new_base + i] = self.k[old_base + i]
      new_v[new_base + i] = self.v[old_base + i]
    }
  }
  self.k = new_k
  self.v = new_v
  self.capacity = target
  target
}

///|
/// Reset the cache to empty without freeing or reallocating its storage.
///
/// Keeps `capacity` as-is: a session that has already grown to a long context
/// will need it again, and shrinking would only trade memory for copies.
pub fn KVCache::reset(self : KVCache) -> Unit {
  self.len = 0
}

///|
/// Scratch buffers reused across tokens, so the hot path allocates nothing.
#derive(Debug)
pub(all) struct Scratch {
  /// Current hidden state, `n_embd`.
  hidden : FixedArray[Float]
  /// Normalized copy feeding attention or the FFN.
  normed : FixedArray[Float]
  /// Query projection, `n_head * head_dim`.
  q : FixedArray[Float]
  /// Key projection for the current token, `n_head_kv * head_dim`.
  k : FixedArray[Float]
  /// Value projection for the current token.
  v : FixedArray[Float]
  /// Attention output, `n_head * head_dim`.
  attn : FixedArray[Float]
  /// Projected attention result, `n_embd`.
  proj : FixedArray[Float]
  /// SwiGLU intermediate, `n_ff`.
  gate : FixedArray[Float]
  up : FixedArray[Float]
  /// Logits, `vocab_size`.
  logits : FixedArray[Float]
  /// Attention scores for one head over the cached positions.
  scores : FixedArray[Float]
}

///|
/// Allocate the scratch buffers for a config.
pub fn Scratch::new(config : ModelConfig) -> Scratch {
  let n_embd = config.n_embd
  let kv_dim = config.kv_dim()
  {
    hidden: FixedArray::make(n_embd, 0.0),
    normed: FixedArray::make(n_embd, 0.0),
    q: FixedArray::make(n_embd, 0.0),
    k: FixedArray::make(kv_dim, 0.0),
    v: FixedArray::make(kv_dim, 0.0),
    attn: FixedArray::make(n_embd, 0.0),
    proj: FixedArray::make(n_embd, 0.0),
    gate: FixedArray::make(config.n_ff, 0.0),
    up: FixedArray::make(config.n_ff, 0.0),
    logits: FixedArray::make(config.vocab_size, 0.0),
    // One score per cached position plus the current one.
    scores: FixedArray::make(config.context_length + 1, 0.0),
  }
}

///|
/// Build a `Model` from a parsed GGUF file, allocating weights and cache.
///
/// Every tensor is looked up by the names this architecture uses; a missing
/// tensor is an error naming it, never a silent zero. The LM head falls back to
/// the embedding matrix when `output.weight` is absent, which is how tied
/// models are stored.
pub fn Model::load(f : @gguf.GgufFile) -> Result[Model, ModelError] {
  let config = match ModelConfig::from_gguf(f) {
    Ok(c) => c
    Err(e) => return Err(e)
  }
  let token_embd = match load_matrix(f, "token_embd.weight") {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let output_norm = match load_vector(f, "output_norm.weight") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if output_norm.data.length() != config.n_embd {
    return Err(
      TensorShape(
        name="output_norm.weight",
        expected="\{config.n_embd} elements",
        found="\{output_norm.data.length()}",
      ),
    )
  }
  let layers : Array[LayerWeights] = []
  let kv_dim = config.kv_dim()
  for i = 0; i < config.n_layer; i = i + 1 {
    let p = "blk.\{i}."
    let attn_norm = match load_vector(f, p + "attn_norm.weight") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let wq = match load_matrix(f, p + "attn_q.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let wk = match load_matrix(f, p + "attn_k.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let wv = match load_matrix(f, p + "attn_v.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let wo = match load_matrix(f, p + "attn_output.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    // Optional projection biases. Presence is probed on the tensor directory
    // rather than on a config flag: a GGUF either carries the tensors or not,
    // and llama-family files carry none.
    let bq = match load_optional_vector(f, p + "attn_q.bias", config.n_embd) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let bk = match load_optional_vector(f, p + "attn_k.bias", kv_dim) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let bv = match load_optional_vector(f, p + "attn_v.bias", kv_dim) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let ffn_norm = match load_vector(f, p + "ffn_norm.weight") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let w_gate = match load_matrix(f, p + "ffn_gate.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let w_up = match load_matrix(f, p + "ffn_up.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let w_down = match load_matrix(f, p + "ffn_down.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    // Shape checks: anything that disagrees with the config would produce
    // wrong-but-plausible numbers rather than an obvious failure.
    match
      check_layer_shapes(
        config, i, attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down,
      ) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    layers.push({
      attn_norm,
      wq,
      wk,
      wv,
      wo,
      bq,
      bk,
      bv,
      ffn_norm,
      w_gate,
      w_up,
      w_down,
    })
  }
  let output = if config.tied_lm_head {
    // Tied: reuse the embedding payload rather than copying 40 MB.
    { ..token_embd, name: "token_embd.weight (tied lm head)", }
  } else {
    match load_matrix(f, "output.weight") {
      Ok(m) => m
      Err(e) => return Err(e)
    }
  }
  let cache = KVCache::new(
    config.n_layer,
    config.n_head_kv,
    config.head_dim,
    config.context_length,
  )
  let scratch = Scratch::new(config)
  Ok({ config, token_embd, layers, output_norm, output, cache, scratch, })
}

///|
/// Load `name` as a vector when the tensor exists, or `None` when it does not.
///
/// Presence is decided by the tensor directory, not by an architecture flag:
/// llama/SmolLM2 files have no bias tensors at all, and Qwen2 has three per
/// layer. A present-but-wrong-length bias is an error rather than a truncation,
/// because adding a short vector would silently corrupt every later element.
fn load_optional_vector(
  f : @gguf.GgufFile,
  name : String,
  expected_len : Int32,
) -> Result[Vector?, ModelError] {
  if f.tensor(name) is None {
    return Ok(None)
  }
  let v = match load_vector(f, name) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  if v.data.length() != expected_len {
    return Err(
      TensorShape(
        name~,
        expected="\{expected_len} elements",
        found="\{v.data.length()}",
      ),
    )
  }
  Ok(Some(v))
}

///|
/// Add an optional bias to `dst[0..len)` in place.
///
/// Kept as one small function so the three projection sites share the shape
/// test; when `bias` is `None` (every llama-family model) this is a single
/// option check per projection, not a per-element branch.
fn add_bias_opt(dst : FixedArray[Float], bias : Vector?, len : Int32) -> Unit {
  match bias {
    None => ()
    Some(b) => {
      let src = b.data
      for i = 0; i < len; i = i + 1 {
        dst[i] = dst[i] + src[i]
      }
    }
  }
}

///|
/// Verify one layer's tensor shapes against the config.
fn check_layer_shapes(
  config : ModelConfig,
  i : Int32,
  attn_norm : Vector,
  wq : Matrix,
  wk : Matrix,
  wv : Matrix,
  wo : Matrix,
  ffn_norm : Vector,
  w_gate : Matrix,
  w_up : Matrix,
  w_down : Matrix,
) -> Result[Unit, ModelError] {
  let n_embd = config.n_embd
  let kv_dim = config.kv_dim()
  let p = "blk.\{i}."
  let checks : Array[(String, Bool, String)] = [
    (
      p + "attn_norm.weight",
      attn_norm.data.length() == n_embd,
      "\{n_embd} elements",
    ),
    (
      p + "attn_q.weight",
      wq.cols == n_embd && wq.rows == n_embd,
      "\{n_embd}x\{n_embd}",
    ),
    (
      p + "attn_k.weight",
      wk.cols == n_embd && wk.rows == kv_dim,
      "\{n_embd}x\{kv_dim}",
    ),
    (
      p + "attn_v.weight",
      wv.cols == n_embd && wv.rows == kv_dim,
      "\{n_embd}x\{kv_dim}",
    ),
    (
      p + "attn_output.weight",
      wo.cols == n_embd && wo.rows == n_embd,
      "\{n_embd}x\{n_embd}",
    ),
    (
      p + "ffn_norm.weight",
      ffn_norm.data.length() == n_embd,
      "\{n_embd} elements",
    ),
    (
      p + "ffn_gate.weight",
      w_gate.cols == n_embd && w_gate.rows == config.n_ff,
      "\{n_embd}x\{config.n_ff}",
    ),
    (
      p + "ffn_up.weight",
      w_up.cols == n_embd && w_up.rows == config.n_ff,
      "\{n_embd}x\{config.n_ff}",
    ),
    (
      p + "ffn_down.weight",
      w_down.cols == config.n_ff && w_down.rows == n_embd,
      "\{config.n_ff}x\{n_embd}",
    ),
  ]
  for c in checks {
    let (name, ok, expected) = c
    if !ok {
      let found = match name {
        n if n.contains("attn_norm") || n.contains("ffn_norm") =>
          "\{if n.contains("attn_norm") { attn_norm.data.length() } else { ffn_norm.data.length() }} elements"
        n if n.contains("attn_q") => "\{wq.cols}x\{wq.rows}"
        n if n.contains("attn_k") => "\{wk.cols}x\{wk.rows}"
        n if n.contains("attn_v") => "\{wv.cols}x\{wv.rows}"
        n if n.contains("attn_output") => "\{wo.cols}x\{wo.rows}"
        n if n.contains("ffn_gate") => "\{w_gate.cols}x\{w_gate.rows}"
        n if n.contains("ffn_up") => "\{w_up.cols}x\{w_up.rows}"
        _ => "\{w_down.cols}x\{w_down.rows}"
      }
      return Err(TensorShape(name~, expected~, found~))
    }
  }
  Ok(())
}

///|
/// Root-mean-square normalization, in place into `out`.
///
/// `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`. The mean and the
/// reciprocal square root are computed in `Float` to match the reference, which
/// does the same arithmetic in `float`.
fn rms_norm(
  x : FixedArray[Float],
  weight : FixedArray[Float],
  out : FixedArray[Float],
  n : Int32,
  eps : Double,
) -> Unit {
  let mut sum_sq : Float = 0.0
  for i = 0; i < n; i = i + 1 {
    let xi = x[i]
    sum_sq = sum_sq + xi * xi
  }
  let mean_sq = sum_sq / Float::from_int(n)
  let scale = Float::from_double(1.0 / (mean_sq.to_double() + eps).sqrt())
  for i = 0; i < n; i = i + 1 {
    out[i] = x[i] * scale * weight[i]
  }
}

///|
/// Swish (SiLU): `x * sigmoid(x)`, computed without overflow for large |x|.
fn silu(x : Float) -> Float {
  let xd = x.to_double()
  // For very negative x, exp(-x) overflows to inf and x*sigmoid -> -0, which is
  // the correct limit; the branch avoids the inf*0 that would give NaN.
  if xd < -30.0 {
    0.0
  } else {
    Float::from_double(xd / (1.0 + @math.exp(-xd)))
  }
}

///|
/// Rotary position embedding over one head's `head_dim` values.
///
/// The angle for pair `i` is the same in both variants:
/// `theta^(-2i/head_dim) * pos`. Only which two values form a pair differs,
/// matching llama.cpp's `ggml_rope` implementations:
///
/// - `NORMAL` (`GGML_ROPE_TYPE_NORMAL`, llama / SmolLM2) pairs consecutive
///   values `(x[2i], x[2i+1])`, yielding `[cscscscs]` across the head. This is
///   llama.cpp's `rope_norm` / `rope_yarn` fast path.
/// - `NEOX` (`GGML_ROPE_TYPE_NEOX`, Qwen2) pairs `(x[i], x[i + n_rot/2])`,
///   yielding `[ccccssss]`. This is llama.cpp's `rope_neox`, whose pair index
///   runs over the first half of the rotated block; the second element of the
///   pair is offset by `n_rot/2`, not by `1`.
///
/// Using the wrong variant produces fluent-looking but numerically wrong text,
/// which is why the config never guesses it.
///
/// `n_rot` may be smaller than `head_dim` (partial rotation); dimensions past
/// `n_rot` are left untouched by both variants.
fn rope_in_place(
  x : FixedArray[Float],
  offset : Int32,
  pos : Int32,
  head_dim : Int32,
  n_rot : Int32,
  theta : Double,
  rope_type : RopeType,
) -> Unit {
  let n_pairs = n_rot / 2
  match rope_type {
    NORMAL =>
      // Unchanged from the original llama implementation: pair (2i, 2i+1).
      for i = 0; i < n_pairs; i = i + 1 {
        // freq = theta^(-2i/head_dim)
        let exponent = -2.0 * i.to_double() / head_dim.to_double()
        let freq = @math.pow(theta, exponent)
        let angle = pos.to_double() * freq
        let c = Float::from_double(@math.cos(angle))
        let s = Float::from_double(@math.sin(angle))
        let a = x[offset + 2 * i]
        let b = x[offset + 2 * i + 1]
        x[offset + 2 * i] = a * c - b * s
        x[offset + 2 * i + 1] = a * s + b * c
      }
    NEOX => {
      // Half-split pairs (i, i + n_rot/2); i runs over the first half only.
      // The frequency index is still `i`, so the first and second half of the
      // rotated block are two interleaved frequency sequences of length
      // n_rot/2, not two copies of the same rotation.
      let half = n_pairs
      for i = 0; i < n_pairs; i = i + 1 {
        let exponent = -2.0 * i.to_double() / head_dim.to_double()
        let freq = @math.pow(theta, exponent)
        let angle = pos.to_double() * freq
        let c = Float::from_double(@math.cos(angle))
        let s = Float::from_double(@math.sin(angle))
        let a = x[offset + i]
        let b = x[offset + half + i]
        x[offset + i] = a * c - b * s
        x[offset + half + i] = a * s + b * c
      }
    }
  }
}

///|
/// Forward one token at `pos`, writing `vocab_size` logits into
/// `scratch.logits`.
///
/// The KV cache is written at `pos` for every layer; the caller advances
/// `cache.len` after the token is accepted, so a prefill loop and a decode step
/// share this one entry point.
///
/// Grows the cache when `pos` no longer fits: growth doubles the allocation
/// until it covers `pos`, capped at the model's context length, so a long
/// prompt silently extends the cache while a prompt beyond the context still
/// fails with `ContextOverflow`.
pub fn Model::forward(
  self : Model,
  token : Int32,
  pos : Int32,
  output_projection? : (FixedArray[Float], FixedArray[Float]) -> Result[
    Unit,
    ModelError,
  ],
  matrix_projection? : (Matrix, FixedArray[Float], FixedArray[Float]) -> Result[
    Unit,
    ModelError,
  ],
) -> Result[Unit, ModelError] {
  let cfg = self.config
  if pos >= self.cache.limit {
    return Err(ContextOverflow(pos~, max_len=self.cache.limit))
  }
  if pos >= self.cache.capacity {
    // Double until the position fits. Starting from the current capacity keeps
    // the amortized copy cost linear: each position is moved O(log(limit))
    // times at most.
    let mut target = self.cache.capacity
    while target <= pos {
      target = target * 2
    }
    self.cache.grow_to(target) |> ignore
  }
  if token < 0 || token >= cfg.vocab_size {
    return Err(
      BadValue(key="token_id", detail="\{token} is outside the vocabulary"),
    )
  }
  let n_embd = cfg.n_embd
  let head_dim = cfg.head_dim
  let n_head = cfg.n_head
  let n_head_kv = cfg.n_head_kv
  let kv_dim = cfg.kv_dim()
  let sc = self.scratch
  fn project(
    weight : Matrix,
    x : FixedArray[Float],
    y : FixedArray[Float],
  ) -> Unit raise ModelError {
    if matrix_projection is Some(hook) && weight.ty.id == 8 {
      match hook(weight, x, y) {
        Ok(_) => ()
        Err(error) => raise error
      }
    } else {
      weight.matvec(x, y)
    }
  }
  // 1. Token embedding: row `token` of the embedding matrix.
  match self.token_embd.dequant_row(token, sc.hidden) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  for layer_idx = 0; layer_idx < cfg.n_layer; layer_idx = layer_idx + 1 {
    let lw = self.layers[layer_idx]
    // 2. Pre-attention RMSNorm.
    rms_norm(sc.hidden, lw.attn_norm.data, sc.normed, n_embd, cfg.rms_eps)
    // 3. Q/K/V projections.
    try {
      project(lw.wq, sc.normed, sc.q)
      project(lw.wk, sc.normed, sc.k)
      project(lw.wv, sc.normed, sc.v)
    } catch {
      error => return Err(error)
    }
    // Qwen2 biases, applied after the projection and before RoPE. llama-family
    // files have none, in which case this costs one option check each.
    add_bias_opt(sc.q, lw.bq, n_embd)
    add_bias_opt(sc.k, lw.bk, kv_dim)
    add_bias_opt(sc.v, lw.bv, kv_dim)
    // 4. RoPE, applied to Q and K only, once per token. Because the rotated K is
    // stored in the cache, cached positions are never re-rotated.
    for h = 0; h < n_head; h = h + 1 {
      rope_in_place(
        sc.q,
        h * head_dim,
        pos,
        head_dim,
        cfg.n_rot,
        cfg.rope_theta,
        cfg.rope_type,
      )
    }
    for h = 0; h < n_head_kv; h = h + 1 {
      rope_in_place(
        sc.k,
        h * head_dim,
        pos,
        head_dim,
        cfg.n_rot,
        cfg.rope_theta,
        cfg.rope_type,
      )
    }
    // 5. Append K/V for this position.
    let base = layer_idx * n_head_kv * self.cache.capacity * head_dim
    for h = 0; h < n_head_kv; h = h + 1 {
      let kc = base + h * self.cache.capacity * head_dim + pos * head_dim
      for d = 0; d < head_dim; d = d + 1 {
        self.cache.k[kc + d] = sc.k[h * head_dim + d]
        self.cache.v[kc + d] = sc.v[h * head_dim + d]
      }
    }
    // 6. Attention over positions 0..=pos.
    let n_pos = pos + 1
    let scale = Float::from_double(1.0 / head_dim.to_double().sqrt())
    let heads_per_kv = cfg.heads_per_kv()
    for h = 0; h < n_head; h = h + 1 {
      let kvh = h / heads_per_kv
      let kbase = base + kvh * self.cache.capacity * head_dim
      // Scores: one dot product per cached position.
      for p = 0; p < n_pos; p = p + 1 {
        let mut dot : Float = 0.0
        let kb = kbase + p * head_dim
        for d = 0; d < head_dim; d = d + 1 {
          dot = dot + sc.q[h * head_dim + d] * self.cache.k[kb + d]
        }
        sc.scores[p] = dot * scale
      }
      // Softmax, with the max subtracted first to keep exp in range.
      let mut max_score : Float = sc.scores[0]
      for p = 1; p < n_pos; p = p + 1 {
        if sc.scores[p] > max_score {
          max_score = sc.scores[p]
        }
      }
      let mut denom : Float = 0.0
      for p = 0; p < n_pos; p = p + 1 {
        let e = @math.expf(sc.scores[p] - max_score)
        sc.scores[p] = e
        denom = denom + e
      }
      let inv : Float = 1.0 / denom
      // Weighted sum of cached values into this head's slice of `attn`.
      let ob = h * head_dim
      for d = 0; d < head_dim; d = d + 1 {
        sc.attn[ob + d] = 0.0
      }
      for p = 0; p < n_pos; p = p + 1 {
        let w = sc.scores[p] * inv
        let vb = kbase + p * head_dim
        for d = 0; d < head_dim; d = d + 1 {
          sc.attn[ob + d] = sc.attn[ob + d] + w * self.cache.v[vb + d]
        }
      }
    }
    // 7. Output projection + residual.
    project(lw.wo, sc.attn, sc.proj) catch {
      error => return Err(error)
    }
    for i = 0; i < n_embd; i = i + 1 {
      sc.hidden[i] = sc.hidden[i] + sc.proj[i]
    }
    // 8. Pre-FFN RMSNorm and SwiGLU.
    rms_norm(sc.hidden, lw.ffn_norm.data, sc.normed, n_embd, cfg.rms_eps)
    // Gate and up share their input, so one fused pass computes both.
    if matrix_projection is Some(_) &&
      (lw.w_gate.ty.id == 8 || lw.w_up.ty.id == 8) {
      try {
        project(lw.w_gate, sc.normed, sc.gate)
        project(lw.w_up, sc.normed, sc.up)
      } catch {
        error => return Err(error)
      }
    } else {
      matvec_pair(lw.w_gate, lw.w_up, sc.normed, sc.gate, sc.up)
    }
    for i = 0; i < cfg.n_ff; i = i + 1 {
      sc.gate[i] = silu(sc.gate[i]) * sc.up[i]
    }
    project(lw.w_down, sc.gate, sc.proj) catch {
      error => return Err(error)
    }
    for i = 0; i < n_embd; i = i + 1 {
      sc.hidden[i] = sc.hidden[i] + sc.proj[i]
    }
  }
  ignore(kv_dim)
  // 9. Final norm and LM head.
  rms_norm(sc.hidden, self.output_norm.data, sc.normed, n_embd, cfg.rms_eps)
  match output_projection {
    Some(project) => project(sc.normed, sc.logits)
    None =>
      try project(self.output, sc.normed, sc.logits) catch {
        error => Err(error)
      } noraise {
        _ => Ok(())
      }
  }
}

///|
/// The logits produced by the most recent `forward`.
pub fn Model::logits(self : Model) -> FixedArray[Float] {
  self.scratch.logits
}

///|
pub extend Model with @debug.Debug::{to_repr}

///|
pub extend LayerWeights with @debug.Debug::{to_repr}

///|
pub extend KVCache with @debug.Debug::{to_repr}

///|
pub extend Scratch with @debug.Debug::{to_repr}

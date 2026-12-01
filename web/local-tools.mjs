const IDENTITY = /(?:你是什么|你是谁|你是干什么的|你(?:的)?智商|智商怎么|what are you|who are you)/i;
const INSULT = /(?:低|笨|蠢|垃圾|一坨)/i;
const CALCULATION = /(?:计算|算一下|算算|等于|结果|step)/i;

function rounded(value) {
  return Number.parseFloat(value.toPrecision(12)).toString();
}

function tokenize(expression) {
  const compact = expression.replace(/\s+/g, '');
  const tokens = compact.match(/\d+(?:\.\d+)?|[-+*/()]/g) || [];
  return tokens.join('') === compact ? tokens : null;
}

function evaluate(tokens) {
  let index = 0;
  const peek = () => tokens[index];
  const take = () => tokens[index++];

  function factor() {
    const token = take();
    if (token === '(') {
      const value = expression();
      if (take() !== ')') throw new Error('unbalanced parentheses');
      return value;
    }
    if (token === '+' || token === '-') {
      const value = factor();
      return token === '-' ? -value : value;
    }
    if (token === undefined || !/^\d/.test(token)) throw new Error('expected number');
    return Number(token);
  }

  function term() {
    let value = factor();
    while (peek() === '*' || peek() === '/') {
      const operator = take();
      const right = factor();
      if (operator === '/' && right === 0) throw new Error('division by zero');
      value = operator === '*' ? value * right : value / right;
    }
    return value;
  }

  function expression() {
    let value = term();
    while (peek() === '+' || peek() === '-') {
      const operator = take();
      const right = term();
      value = operator === '+' ? value + right : value - right;
    }
    return value;
  }

  const value = expression();
  if (index !== tokens.length || !Number.isFinite(value)) throw new Error('invalid expression');
  return value;
}

function calculate(prompt) {
  const normalized = prompt
    .replace(/[，,]/g, '')
    .replace(/×/g, '*')
    .replace(/÷/g, '/');
  const match = normalized.match(/(?:^|\s|-?\d+\s*)[-+]?\d+(?:\.\d+)?(?:\s*[-+*/]\s*[-+]?\d+(?:\.\d+)?)+/);
  if (!match) return null;
  const expression = match[0].trim();
  const asksToCalculate = CALCULATION.test(prompt);
  if (!asksToCalculate && normalized.trim() !== expression) return null;
  const tokens = tokenize(expression);
  if (!tokens) return null;

  let value;
  try {
    value = evaluate(tokens);
  } catch {
    return null;
  }

  const additionChain = /^-?\d+(?:\.\d+)?(?:\s*[+-]\s*\d+(?:\.\d+)?)+$/.test(expression);
  if (additionChain) {
    const parts = expression.match(/-?\d+(?:\.\d+)?|[+-]/g);
    let accumulator = Number(parts[0]);
    const steps = [`${parts[0]} = ${rounded(accumulator)}`];
    for (let i = 1; i < parts.length; i += 2) {
      const operator = parts[i];
      const operand = Number(parts[i + 1]);
      accumulator = operator === '+' ? accumulator + operand : accumulator - operand;
      steps.push(`${operator} ${parts[i + 1]}  →  ${rounded(accumulator)}`);
    }
    steps.push(`结果：${rounded(value)}`);
    return steps.join('\n');
  }

  return `表达式：${expression}\n按乘除优先、括号优先计算\n结果：${rounded(value)}`;
}

/// Deterministic answers for narrow questions where a model answer adds risk.
/// An explicit marker in the UI makes the provenance visible.
export function answerLocally(prompt) {
  const text = prompt.trim();
  if (!text || text.length > 160) return null;

  if (IDENTITY.test(text)) {
    const complaint = INSULT.test(text)
      ? '\n刚才的重复或不通顺回答说明小模型的生成质量有限；格式匹配和采样设置不能保证答案准确。'
      : '';
    return {
      kind: 'identity',
      text:
        '我是 MoonLM 的本地推理演示：推理引擎由 MoonBit 编译为 JavaScript，' +
        '并在浏览器 Worker 中运行。普通回答来自当前加载的小模型，页面不调用远程推理 API。' +
        complaint,
    };
  }

  const calculation = calculate(text);
  if (calculation) return { kind: 'calculator', text: calculation };
  return null;
}

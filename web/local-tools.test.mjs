import assert from 'node:assert/strict';
import test from 'node:test';

import { answerLocally } from './local-tools.mjs';

test('identity questions use an accurate local answer', () => {
  const answer = answerLocally('你是什么，你智商怎么这么低');
  assert.equal(answer.kind, 'identity');
  assert.match(answer.text, /MoonBit/);
  assert.match(answer.text, /不能保证答案准确/);
});

test('addition explains each accumulated result', () => {
  const answer = answerLocally('请逐步计算 1+2+3+4+5，每步列出累加结果');
  assert.equal(answer.kind, 'calculator');
  assert.match(answer.text, /\+ 2  →  3/);
  assert.match(answer.text, /\+ 5  →  15/);
  assert.match(answer.text, /结果：15/);
});

test('mixed arithmetic respects precedence', () => {
  const answer = answerLocally('计算 2 + 3 * 4');
  assert.match(answer.text, /结果：14/);
});

test('ordinary generation prompts remain on the model path', () => {
  assert.equal(answerLocally('What is the capital of France?'), null);
  assert.equal(answerLocally('请解释 1+2 在生活里有什么意义'), null);
});

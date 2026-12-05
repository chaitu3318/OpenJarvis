import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import { describeEvent, Mindscope } from './Mindscope';

describe('Mindscope', () => {
  it('describes each kind of mind event', () => {
    expect(describeEvent({ kind: 'recall', ts: 1, query: 'tea', hits: [{}, {}] }))
      .toBe('Recalled 2 memories for "tea"');
    expect(describeEvent({ kind: 'recall', ts: 1, query: 'x', hits: [{}] }))
      .toBe('Recalled 1 memory for "x"');
    expect(describeEvent({ kind: 'council', ts: 1, stage: 'doubt', text: 'Missing edge case' }))
      .toBe('Doubt: Missing edge case');
    expect(describeEvent({ kind: 'nightshift', ts: 1, consolidated: 5, directive: 'Be brief.' }))
      .toBe('Consolidated 5 episodes into: Be brief.');
    expect(describeEvent({ kind: 'nightshift', ts: 1, consolidated: 0, pruned: 2 }))
      .toBe('Consolidated 0 episodes, pruned 2');
    expect(describeEvent({ kind: 'tempo', ts: 1, from: 'focus', to: 'calm' }))
      .toBe('Mode focus → calm');
    expect(describeEvent({ kind: 'compass', ts: 1, action: 'add_goal', goal: { id: 1, text: 'Plan trip', priority: 'active', note: '' } }))
      .toBe('add goal: Plan trip');
    expect(describeEvent({ kind: 'pricewatch', ts: 1, name: 'Kettle', currency: 'USD', price: 25, target_price: 30 }))
      .toBe('Price alert: Kettle now USD 25 (target 30)');
  });

  it('renders the empty panel before data arrives', () => {
    const html = renderToStaticMarkup(<Mindscope pollMs={60000} />);
    expect(html).toContain('Mindscope');
    expect(html).toContain('Live thoughts');
    expect(html).toContain('Compass isn');
  });
});

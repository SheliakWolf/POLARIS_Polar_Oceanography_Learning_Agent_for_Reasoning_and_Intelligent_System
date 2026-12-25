'use strict';
// Synthetic inputs only. Run with node --test scripts/test_m5_core.js.
const test = require('node:test');
const assert = require('node:assert/strict');
const createSearch = require('../app/m5_engine');

const vocab = {
  methods: {CTD: {aliases: [], zh: '温盐深剖面仪'}},
  objects: {salinity: {aliases: [], zh: '盐度', family: '变量'}},
  criteria: {},
};

function paper(id, links) {
  return {
    id, title: 'Synthetic test', regions: ['罗斯海'], time_range: [],
    methods: [{term: 'CTD', roles: ['观测'], flags: [], proof: [0]}],
    objects: [{term: 'salinity', roles: ['核心对象'], flags: [], proof: [1]}],
    proof: [[1, 'CTD'], [2, 'salinity'], [3, 'CTD + salinity']],
    criteria: [], article: [], links,
  };
}

const link = {
  m: 'CTD', o: 'salinity', state: '直接关联', proof: [2], flags: [],
  tags: [{types: ['直接测量'], proof: [2]}],
};
const api = createSearch({vocab, papers: [paper('0001', [link]), paper('0002', [])]});

test('separate supported relations from co-occurrence', () => {
  const {main, more, parsed} = api.search('罗斯海 温盐深 盐度');
  assert.deepEqual(main.map(r => r.p.id), ['0001']);
  assert.deepEqual(more.map(r => r.p.id), ['0002']);
  const evidence = api.support(main[0], parsed);
  assert.deepEqual(main[0].p.proof[evidence.ids[0]], [3, 'CTD + salinity']);
});

test('match English terms and require the requested relation type', () => {
  assert.equal(api.search('CTD salinity 直接测量').main.length, 1);
  const other = api.search('CTD salinity 机制解释');
  assert.equal(other.main.length + other.more.length, 0);
});

test('filter by region and explicit exclusions', () => {
  for (const query of ['威德尔海 CTD', '盐度 排除 CTD']) {
    const {main, more} = api.search(query);
    assert.equal(main.length + more.length, 0);
  }
});

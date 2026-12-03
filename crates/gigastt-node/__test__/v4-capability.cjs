// Model-free checks against the actual addon, with or without v4-mkl.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const override = process.env.GIGASTT_TEST_ADDON;
const { V4Engine, v4Supported } = require(override ? path.resolve(override) : '../loader.js');
const supported = process.argv.includes('--v4-mkl');
assert.equal(v4Supported(), supported);
assert.equal(typeof V4Engine.prototype.transcribeFile, 'function');
assert.equal(typeof V4Engine.loadCtc, 'function');
assert.equal(typeof V4Engine.loadMultilingualV2, 'function');

const emptyPack = fs.mkdtempSync(path.join(os.tmpdir(), 'gigastt-node-v4-'));
try {
  const loaders = [
    (style) => new V4Engine(emptyPack, emptyPack, style),
    (style) => V4Engine.loadCtc(emptyPack, emptyPack, style),
    (style) => V4Engine.loadMultilingualV2(emptyPack, emptyPack, style),
  ];
  for (const load of loaders) {
    assert.throws(() => load('auto'), supported ? /InvalidArgument:/ : /UnsupportedCapability:/);
    for (const style of ['raw', 'e2e']) {
      assert.throws(() => load(style), supported ? /ModelNotFound:/ : /UnsupportedCapability:/);
    }
  }

  for (const hint of ['', 'xx', 'ru,kk']) {
    const load = () => V4Engine.loadMultilingualV2(emptyPack, emptyPack, 'e2e', hint);
    assert.throws(load, supported ? /InvalidArgument:.*language hint/ : /UnsupportedCapability:/);
  }
  for (const hint of [null, 'auto', 'KZ', 'ru-en']) {
    const load = () => V4Engine.loadMultilingualV2(emptyPack, emptyPack, 'e2e', hint);
    assert.throws(load, supported ? /ModelNotFound:/ : /UnsupportedCapability:/);
  }
} finally {
  fs.rmdirSync(emptyPack);
}

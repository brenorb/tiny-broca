"""Browser WAV conversion must preserve waveform shape instead of clipping."""
from pathlib import Path
import shutil
import subprocess
import unittest


class WebAudioTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'requires Node.js for the browser WAV encoder')
    def test_pcm16_headroom_and_unchanged_in_range_levels(self):
        page = Path(__file__).resolve().parents[1] / 'web/public/index.html'
        program = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const source = fs.readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('function wav(');
assert.ok(start >= 0);
eval(source.slice(start, source.indexOf('\n}', start) + 2));
(async () => {
  const input = Float32Array.from([-2, -1, -.25, 0, .25, 1, 2]);
  const encoded = new DataView(await wav(input, 24000).arrayBuffer());
  assert.equal(encoded.getUint16(22, true), 1); // mono
  assert.equal(encoded.getUint32(24, true), 24000);
  assert.equal(encoded.getUint16(34, true), 16);
  assert.equal(encoded.getUint32(40, true), input.length * 2);
  assert.deepEqual(Array.from(input, (_, i) => encoded.getInt16(44 + 2*i, true)),
                   [-32767, -16383, -4095, 0, 4095, 16383, 32767]);
  assert.equal(input[0], -2); // conversion does not alter the model's output
  const bounded = Float32Array.from([-.9, -.3, 0, .3, .9]);
  const legacy = new DataView(new ArrayBuffer(bounded.length * 2));
  bounded.forEach((s, i) => legacy.setInt16(i*2, Math.max(-1, Math.min(1, s))*32767, true));
  const result = new Uint8Array(await wav(bounded, 24000).arrayBuffer());
  assert.deepEqual(result.slice(44), new Uint8Array(legacy.buffer));
  const silence = new DataView(await wav(new Float32Array(3), 24000).arrayBuffer());
  assert.deepEqual([0,1,2].map(i => silence.getInt16(44+2*i, true)), [0,0,0]);
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        result = subprocess.run([shutil.which('node'), '-e', program, str(page)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

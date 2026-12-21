"""Tests for scripts/convert_threat32.py (run: python3 -m unittest tests/test_convert_threat32.py)."""

import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("convert_threat32", ROOT / "scripts" / "convert_threat32.py")
cv = importlib.util.module_from_spec(spec)
sys.modules["convert_threat32"] = cv
spec.loader.exec_module(cv)

DIMS = cv.Dims(primary_rows=5, aux_rows=3)


def pattern(n, seed):
    return bytes((i * 31 + seed * 17 + (i >> 8)) & 255 for i in range(n))


def attack_map():
    classes = [0] * 32
    for code in range(1, 31):
        if code & 15 not in (8, 15):
            classes[code] = code % 14
    return struct.pack("<32i", *classes)


def make_bundle(path: Path, mutate=None):
    path.mkdir(parents=True, exist_ok=True)
    files = {name: pattern(size, i + 1) for i, (name, size) in enumerate(DIMS.sizes().items())}
    files["piece-attack-map.bin"] = attack_map()
    if mutate:
        mutate(files)
    meta = {
        "format": cv.MANIFEST_FORMAT,
        "files": {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in files.items()},
    }
    for name, data in files.items():
        (path / name).write_bytes(data)
    (path / "manifest.json").write_text(json.dumps(meta))
    return files


def reference_input_to_row(net: bytes, offset, inputs):
    """w[o][i] straight from the reference formula (i // 4) * 128 + o * 4 + i % 4."""
    return bytes(net[offset + (i // 4) * 128 + o * 4 + i % 4] for o in range(32) for i in range(inputs))


class ConverterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def convert(self, files=None):
        src = self.root / "src"
        files = files or make_bundle(src)
        out = cv.convert(src, self.root / "out", dims=DIMS)
        return files, out / "nn.bin"

    def test_layout_is_exact(self):
        files, out = self.convert()
        data = out.read_bytes()
        arch = DIMS.arch
        self.assertEqual(
            arch,
            b"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[5->1024x2],Threat=3,"
            b"Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{LayerStack=8}",
        )
        ver, fhash, n = struct.unpack_from("<III", data)
        self.assertEqual((ver, fhash, n), (0x7AF32F16, 0x5F134AB8 ^ 0x3556474E, len(arch)))
        pos = 12 + n
        self.assertEqual(data[12:pos], arch)
        self.assertEqual(struct.unpack_from("<I", data, pos)[0], 0x5F134AB8)
        pos += 4
        for name in ("ft-bias-int16.bin", "ft-halfka-hm2-int16.bin", "aux-ft-int8.bin"):
            size = len(files[name])
            self.assertEqual(data[pos : pos + size], files[name], name)
            pos += size
        nets = files["networks-by-bucket.bin"]
        for b in range(8):
            net = nets[b * 35204 : (b + 1) * 35204]
            self.assertEqual(struct.unpack_from("<I", data, pos)[0], 0x3556474E)
            pos += 4
            stack = data[pos : pos + 35204]
            pos += 35204
            self.assertEqual(stack[:128], net[:128])  # b0
            self.assertEqual(stack[128 : 128 + 32768], reference_input_to_row(net, 128, 1024))
            o = 128 + 32768
            self.assertEqual(stack[o : o + 128], net[o : o + 128])  # b1
            self.assertEqual(stack[o + 128 : o + 128 + 2048], reference_input_to_row(net, o + 128, 64))
            self.assertEqual(stack[o + 128 + 2048 :], net[o + 128 + 2048 :])  # b2, w2
        self.assertEqual(pos, len(data), "nn.bin must end after the last stack")
        self.assertEqual(pos, cv.expected_size(DIMS))
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), sorted(["nn.bin", *cv.SIDECARS]))
        for target, source in cv.SIDECARS.items():
            self.assertEqual((out.parent / target).read_bytes(), files[source], target)
        self.assertEqual((out.parent / "progress.bin").read_bytes(), files["king-piece-float32.bin"])

    def test_real_dimensions_size(self):
        self.assertEqual(cv.expected_size(cv.Dims()), 372_333_796)
        self.assertEqual(len(cv.header(cv.Dims())), 164)

    def test_rows_are_actually_rewritten(self):
        net = pattern(35204, 9)
        stack = cv.canonical_stack(net)
        self.assertNotEqual(stack, net)
        # input 5 of output 3: reference group 1, lane 3*4+1
        self.assertEqual(stack[128 + 3 * 1024 + 5], net[128 + 128 + 3 * 4 + 1])
        self.assertEqual(stack[35072 - 2048 + 7 * 64 + 63], net[35072 - 2048 + 15 * 128 + 7 * 4 + 3])

    def test_refuses_existing_destination(self):
        _, out = self.convert()
        first = out.read_bytes()
        with self.assertRaisesRegex(cv.ConvertError, "already exists"):
            cv.convert(self.root / "src", self.root / "out", dims=DIMS)
        self.assertEqual(out.read_bytes(), first)
        # An existing empty directory is refused too, never replaced.
        (self.root / "empty").mkdir()
        with self.assertRaisesRegex(cv.ConvertError, "already exists"):
            cv.convert(self.root / "src", self.root / "empty", dims=DIMS)
        self.assertEqual(list((self.root / "empty").iterdir()), [])
        # A second conversion elsewhere is byte-identical, and no staging directory is left.
        again = cv.convert(self.root / "src", self.root / "out2", dims=DIMS)
        self.assertEqual((again / "nn.bin").read_bytes(), first)
        self.assertFalse(any(p.name.startswith(".") for p in self.root.iterdir()))

    def test_failure_leaves_no_destination_or_stage(self):
        src = self.root / "src"
        make_bundle(src)
        real = cv.copy_sidecar
        def boom(*args):
            raise OSError("disk full")
        cv.copy_sidecar = boom
        try:
            with self.assertRaises(OSError):
                cv.convert(src, self.root / "out", dims=DIMS)
        finally:
            cv.copy_sidecar = real
        self.assertEqual([p.name for p in self.root.iterdir()], ["src"])

    def rejects(self, pattern_re, mutate=None, tamper=None):
        src = self.root / "bad"
        make_bundle(src, mutate)
        if tamper:
            tamper(src)
        with self.assertRaisesRegex(cv.ConvertError, pattern_re):
            cv.convert(src, self.root / "badout", dims=DIMS)
        self.assertEqual([p.name for p in self.root.iterdir() if p.name not in ("bad", "real.bin")], [], "nothing published or staged")

    def test_rejects_corrupt_component(self):
        def flip(src):
            p = src / "aux-ft-int8.bin"
            b = bytearray(p.read_bytes())
            b[10] ^= 1
            p.write_bytes(bytes(b))

        self.rejects("sha256 mismatch", tamper=flip)

    def test_rejects_wrong_size_and_missing(self):
        self.rejects("wrong size", tamper=lambda s: (s / "aux-bases.bin").write_bytes(b"x"))
        self.rejects("missing", tamper=lambda s: (s / "aux-relations.bin").unlink())
        self.rejects("missing", tamper=lambda s: (s / "manifest.json").unlink())

    def test_rejects_bad_manifest(self):
        def edit(fn):
            def go(src):
                m = json.loads((src / "manifest.json").read_text())
                fn(m)
                (src / "manifest.json").write_text(json.dumps(m))
            return go

        self.rejects("format", tamper=edit(lambda m: m.update(format="x")))
        self.rejects("file list", tamper=edit(lambda m: m["files"].pop("aux-bases.bin")))
        self.rejects("file list", tamper=edit(lambda m: m["files"].update({"extra.bin": {}})))
        self.rejects("manifest size", tamper=edit(lambda m: m["files"]["aux-bases.bin"].update(size=1)))
        self.rejects("malformed", tamper=edit(lambda m: m["files"]["aux-bases.bin"].update(sha256="AB")))
        self.rejects("not valid JSON", tamper=lambda s: (s / "manifest.json").write_text("{"))
        self.rejects(
            "duplicate keys",
            tamper=lambda s: (s / "manifest.json").write_text('{"format":"a","format":"b"}'),
        )

    def test_rejects_non_integer_size(self):
        def edit(value):
            def go(src):
                m = json.loads((src / "manifest.json").read_text())
                m["files"]["aux-bases.bin"]["size"] = value
                (src / "manifest.json").write_text(json.dumps(m))
            return go

        size = DIMS.sizes()["aux-bases.bin"]
        for value in (float(size), True, str(size), None):
            with self.subTest(value=value):
                self.rejects("manifest size", tamper=edit(value))
        # json.dumps(8192.0) is "8192.0"; also check the literal spelling a hand edit would use.
        self.rejects("manifest size", tamper=lambda s: (s / "manifest.json").write_text(
            (s / "manifest.json").read_text().replace(f'"size": {size}', f'"size": {size}.0', 1)))

    def swap_after_validation(self, name, expect="changed during conversion"):
        """Replace ``name`` by a same-size file with other bytes once validation has passed."""
        src = self.root / "swap"
        make_bundle(src)
        real = cv.check_bundle

        def check_then_swap(*args, **kw):
            bundle = real(*args, **kw)
            path = bundle[name]
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0x55
            path.write_bytes(bytes(data))
            return bundle

        cv.check_bundle = check_then_swap
        try:
            with self.assertRaisesRegex(cv.ConvertError, expect):
                cv.convert(src, self.root / "swapout", dims=DIMS)
        finally:
            cv.check_bundle = real
        self.assertEqual([p.name for p in self.root.iterdir() if p.name != "swap"], [], "nothing published or staged")

    def test_swap_after_validation_is_caught_for_every_source(self):
        for name in DIMS.sizes():
            if name == "original-primary-maps.bin":
                continue  # validated against the manifest but never consumed
            with self.subTest(name=name):
                self.swap_after_validation(name)

    def test_swap_of_attack_map_keeps_valid_classes_but_is_still_rejected(self):
        # Same-size, still-valid classes: only the manifest hash can tell.
        src = self.root / "swap"
        make_bundle(src)
        real = cv.check_bundle

        def check_then_swap(*args, **kw):
            bundle = real(*args, **kw)
            classes = list(struct.unpack("<32i", bundle["piece-attack-map.bin"].read_bytes()))
            classes[1] = (classes[1] + 1) % 14
            bundle["piece-attack-map.bin"].write_bytes(struct.pack("<32i", *classes))
            return bundle

        cv.check_bundle = check_then_swap
        try:
            with self.assertRaisesRegex(cv.ConvertError, "changed during conversion"):
                cv.convert(src, self.root / "swapout", dims=DIMS)
        finally:
            cv.check_bundle = real
        self.assertFalse((self.root / "swapout").exists())

    def test_rejects_bad_attack_map(self):
        def mutate(files):
            classes = list(struct.unpack("<32i", files["piece-attack-map.bin"]))
            classes[1] = 14
            files["piece-attack-map.bin"] = struct.pack("<32i", *classes)

        self.rejects("attack class", mutate=mutate)

    def test_rejects_symlinked_component(self):
        def link(src):
            p = src / "aux-bases.bin"
            data = p.read_bytes()
            p.unlink()
            (self.root / "real.bin").write_bytes(data)
            os.symlink(self.root / "real.bin", p)

        self.rejects("regular file", tamper=link)

    def test_cli(self):
        src = self.root / "src"
        make_bundle(src)
        # The CLI always uses the real dimensions, so a small bundle must be refused cleanly.
        self.assertEqual(cv.main([str(src), str(self.root / "cli")]), 1)
        self.assertFalse((self.root / "cli").exists())

    @unittest.skipUnless(
        os.environ.get("THREAT32_SRC") and os.environ.get("THREAT32_OUT"),
        "set THREAT32_SRC and THREAT32_OUT to check a real conversion",
    )
    def test_real_bundle(self):
        src, out = Path(os.environ["THREAT32_SRC"]), Path(os.environ["THREAT32_OUT"])
        paths = cv.check_bundle(src, cv.Dims())
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(["nn.bin", *cv.SIDECARS]))
        self.assertEqual((out / "nn.bin").stat().st_size, 372_333_796)
        cv.verify_output(out / "nn.bin", paths, cv.Dims())
        for target, source in cv.SIDECARS.items():
            self.assertEqual((out / target).read_bytes(), paths[source].read_bytes(), target)


if __name__ == "__main__":
    unittest.main()

"""Tests for scripts/convert_threat32.py (run: python3 -m unittest tests/test_convert_threat32.py)."""

import hashlib
import importlib.util
import json
import os
import shutil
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

    def convert(self, split=False):
        src = self.root / "src"
        files = make_bundle(src)
        out = cv.convert(src, self.root / "out", dims=DIMS, split=split)
        return files, out

    def check_nn(self, data, files, single):
        """Assert ``data`` is exactly the expected header, transformer, stacks (and tables)."""
        arch = DIMS.single_arch if single else DIMS.arch
        base = (
            b"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[5->1024x2],Threat=3,"
            b"Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{LayerStack=8}"
        )
        self.assertEqual(DIMS.arch, base)
        self.assertEqual(arch, base + b";Tables=1" if single else base)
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
        if single:
            tables = b""
            for name in cv.TABLES:  # raw tables right after the eighth stack, in order
                size = len(files[name])
                self.assertEqual(data[pos : pos + size], files[name], name)
                tables += files[name]
                pos += size
            self.assertEqual(data[pos:], hashlib.sha256(tables).digest())
            pos += 32
        self.assertEqual(pos, len(data), "nn.bin must end after the last item")
        self.assertEqual(pos, cv.expected_size(DIMS, single))

    def test_single_layout_is_exact(self):
        files, out = self.convert()
        self.assertTrue(out.is_file())
        self.check_nn(out.read_bytes(), files, single=True)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["out", "src"])

    def test_split_layout_is_exact_and_unchanged(self):
        files, out = self.convert(split=True)
        self.check_nn((out / "nn.bin").read_bytes(), files, single=False)
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(["nn.bin", *cv.SIDECARS]))
        for target, source in cv.SIDECARS.items():
            self.assertEqual((out / target).read_bytes(), files[source], target)
        self.assertEqual((out / "progress.bin").read_bytes(), files["king-piece-float32.bin"])
        self.assertEqual(sorted(cv.SIDECARS.values()), sorted(cv.TABLES))

    def test_single_is_split_nn_plus_tables(self):
        _, single = self.convert()
        split = cv.convert(self.root / "src", self.root / "split", dims=DIMS, split=True)
        a, b = single.read_bytes(), (split / "nn.bin").read_bytes()
        # Only the architecture string (and its length) differs inside the common prefix.
        n = len(DIMS.arch)
        self.assertEqual(a[12 : 12 + n], DIMS.arch)
        self.assertEqual(a[12 + n : 12 + n + 9], b";Tables=1")
        self.assertEqual(a[12 + n + 9 : 12 + n + 9 + len(b) - 12 - n], b[12 + n :])

    def test_real_dimensions_size(self):
        self.assertEqual(cv.expected_size(cv.Dims(), single=False), 372_333_796)
        self.assertEqual(len(cv.header(cv.Dims(), single=False)), 164)
        self.assertEqual(len(cv.header(cv.Dims())), 173)
        self.assertEqual(sum(cv.Dims().sizes()[n] for n in cv.TABLES), 877_288)
        self.assertEqual(cv.expected_size(cv.Dims()), 372_333_796 + 9 + 877_288 + 32)
        self.assertEqual(cv.expected_size(cv.Dims()), 373_211_125)

    def test_rows_are_actually_rewritten(self):
        net = pattern(35204, 9)
        stack = cv.canonical_stack(net)
        self.assertNotEqual(stack, net)
        # input 5 of output 3: reference group 1, lane 3*4+1
        self.assertEqual(stack[128 + 3 * 1024 + 5], net[128 + 128 + 3 * 4 + 1])
        self.assertEqual(stack[35072 - 2048 + 7 * 64 + 63], net[35072 - 2048 + 15 * 128 + 7 * 4 + 3])

    def test_refuses_existing_destination(self):
        for split in (False, True):
            with self.subTest(split=split):
                out = self.root / f"out{split}"
                dest = cv.convert(self.root / "src", out, dims=DIMS, split=split) if (self.root / "src").exists() else None
                if dest is None:
                    make_bundle(self.root / "src")
                    dest = cv.convert(self.root / "src", out, dims=DIMS, split=split)
                nn = dest / "nn.bin" if split else dest
                first = nn.read_bytes()
                with self.assertRaisesRegex(cv.ConvertError, "already exists"):
                    cv.convert(self.root / "src", out, dims=DIMS, split=split)
                self.assertEqual(nn.read_bytes(), first)
                # An existing empty directory / file is refused too, never replaced.
                empty = self.root / f"empty{split}"
                empty.mkdir() if split else empty.write_bytes(b"")
                with self.assertRaisesRegex(cv.ConvertError, "already exists"):
                    cv.convert(self.root / "src", empty, dims=DIMS, split=split)
                self.assertEqual(list(empty.iterdir()) if split else empty.read_bytes(), [] if split else b"")
                # A second conversion elsewhere is byte-identical.
                again = cv.convert(self.root / "src", self.root / f"out2{split}", dims=DIMS, split=split)
                self.assertEqual((again / "nn.bin" if split else again).read_bytes(), first)
        self.assertFalse(any(p.name.startswith(".") for p in self.root.iterdir()), "no staging left")

    def test_failure_leaves_no_destination_or_stage(self):
        src = self.root / "src"
        make_bundle(src)
        for split, attr in ((True, "copy_sidecar"), (False, "verify_output"), (True, "verify_output")):
            with self.subTest(split=split, attr=attr):
                real = getattr(cv, attr)

                def boom(*args, **kw):
                    raise OSError("disk full")

                setattr(cv, attr, boom)
                try:
                    with self.assertRaises(OSError):
                        cv.convert(src, self.root / "out", dims=DIMS, split=split)
                finally:
                    setattr(cv, attr, real)
                self.assertEqual([p.name for p in self.root.iterdir()], ["src"])

    def test_preexisting_stage_is_never_deleted(self):
        src = self.root / "src"
        make_bundle(src)
        stage = self.root / f".out.tmp-{os.getpid()}"
        # Stale stage FILE (single mode): conversion fails and the file survives untouched.
        stage.write_bytes(b"precious")
        with self.assertRaises(FileExistsError):
            cv.convert(src, self.root / "out", dims=DIMS)
        self.assertEqual(stage.read_bytes(), b"precious")
        self.assertFalse((self.root / "out").exists())
        # Same for a stale stage in split mode (a file there makes mkdir fail).
        with self.assertRaises(FileExistsError):
            cv.convert(src, self.root / "out", dims=DIMS, split=True)
        self.assertEqual(stage.read_bytes(), b"precious")
        stage.unlink()
        # A stale stage DIRECTORY with content survives too, in both modes.
        stage.mkdir()
        (stage / "keep").write_bytes(b"x")
        for split in (False, True):
            with self.assertRaises(FileExistsError):
                cv.convert(src, self.root / "out", dims=DIMS, split=split)
            self.assertEqual((stage / "keep").read_bytes(), b"x")
        self.assertFalse((self.root / "out").exists())

    def test_single_publication_never_clobbers_competing_destination(self):
        src = self.root / "src"
        make_bundle(src)
        out = self.root / "out"
        real = cv.verify_output

        def race(*args, **kw):
            real(*args, **kw)
            out.write_bytes(b"competitor")  # appears after the early check, before publishing

        cv.verify_output = race
        try:
            with self.assertRaisesRegex(cv.ConvertError, "already exists"):
                cv.convert(src, out, dims=DIMS)
        finally:
            cv.verify_output = real
        self.assertEqual(out.read_bytes(), b"competitor")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["out", "src"], "stage removed")

    def rejects(self, pattern_re, mutate=None, tamper=None):
        src = self.root / "bad"
        make_bundle(src, mutate)
        if tamper:
            tamper(src)
        for split in (False, True):
            with self.assertRaisesRegex(cv.ConvertError, pattern_re):
                cv.convert(src, self.root / "badout", dims=DIMS, split=split)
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

    def swap_after_validation(self, name, split, expect="changed during conversion"):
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
                cv.convert(src, self.root / "swapout", dims=DIMS, split=split)
        finally:
            cv.check_bundle = real
        self.assertEqual([p.name for p in self.root.iterdir() if p.name != "swap"], [], "nothing published or staged")

    def test_swap_after_validation_is_caught_for_every_source(self):
        for split in (False, True):
            for name in DIMS.sizes():
                if name == "original-primary-maps.bin":
                    continue  # validated against the manifest but never consumed
                with self.subTest(name=name, split=split):
                    self.swap_after_validation(name, split)

    def test_swap_of_attack_map_keeps_valid_classes_but_is_still_rejected(self):
        # Same-size, still-valid classes: only the manifest hash can tell.
        for split in (False, True):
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
                    cv.convert(src, self.root / "swapout", dims=DIMS, split=split)
            finally:
                cv.check_bundle = real
            self.assertFalse((self.root / "swapout").exists())
            shutil.rmtree(src)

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

    def test_verify_output_detects_damage(self):
        files, out = self.convert()
        paths = cv.check_bundle(self.root / "src", DIMS)
        cv.verify_output(out, paths, DIMS)  # intact
        good = out.read_bytes()
        n = len(good)
        for label, bad in (
            ("flipped digest", good[:-1] + bytes([good[-1] ^ 1])),
            ("flipped table", good[: n - 40] + bytes([good[n - 40] ^ 1]) + good[n - 39 :]),
            ("truncated digest", good[:-1]),
            ("trailing", good + b"\0"),
            ("no tables", good[: n - 877_288 - 32] if False else good[: n - len(b"".join(files[t] for t in cv.TABLES)) - 32]),
        ):
            with self.subTest(label):
                out.write_bytes(bad)
                with self.assertRaises(cv.ConvertError):
                    cv.verify_output(out, paths, DIMS)

    def test_cli(self):
        src = self.root / "src"
        make_bundle(src)
        # The CLI always uses the real dimensions, so a small bundle must be refused cleanly.
        self.assertEqual(cv.main([str(src), str(self.root / "cli")]), 1)
        self.assertEqual(cv.main(["--split", str(src), str(self.root / "cli")]), 1)
        self.assertFalse((self.root / "cli").exists())
        self.assertEqual([p.name for p in self.root.iterdir()], ["src"])

    @unittest.skipUnless(
        os.environ.get("THREAT32_SRC") and os.environ.get("THREAT32_OUT"),
        "set THREAT32_SRC and THREAT32_OUT (the single nn.bin file) to check a real conversion",
    )
    def test_real_bundle(self):
        src, out = Path(os.environ["THREAT32_SRC"]), Path(os.environ["THREAT32_OUT"])
        paths = cv.check_bundle(src, cv.Dims())
        self.assertTrue(out.is_file(), "THREAT32_OUT must be the single-file output")
        self.assertEqual(out.stat().st_size, 373_211_125)
        cv.verify_output(out, paths, cv.Dims())
        tables = b"".join(paths[name].read_bytes() for name in cv.TABLES)
        with out.open("rb") as f:
            f.seek(-(len(tables) + 32), os.SEEK_END)
            self.assertEqual(f.read(), tables + hashlib.sha256(tables).digest())


if __name__ == "__main__":
    unittest.main()

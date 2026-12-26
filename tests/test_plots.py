#!/usr/bin/python
# -*- coding: UTF-8 -*-
import logging
import matplotlib.pyplot as plt
import os
from exeplot import *
from exeplot import __all__ as _plots
from exeplot.__conf__ import configure, configure_fonts
from exeplot.__main__ import _parser, main
from exeplot.plots.__common__ import Binary
from exeplot.plots.entropy import _place_names, data, MIN_ZONE_WIDTH
from exeplot.plots.layout import data as layout_data
from io import StringIO
from itertools import cycle
from tempfile import TemporaryDirectory
from unittest import skipIf, TestCase
from unittest.mock import patch


def iter_files():
    d = os.path.dirname(__file__)
    for fn in os.listdir(d):
        _, ext = os.path.splitext(fn)
        if ext not in [".elf", ".exe", ".macho"]:
            continue
        yield os.path.join(d, fn)


class TestPlots(TestCase):
    @classmethod
    def setUpClass(cls):
        configure()
    
    def test_plot_functions(self):
        for path in iter_files():
            print(f"plotting {path}...")
            for name in _plots:
                print(f" > making {name} chart...")
                plot_func = globals()[name]
                self.assertTrue(hasattr(plot_func, "__args__"))
                p = _parser("test", "...", [])
                plot_func.__args__(p)
                args, ok = (), False
                for i in range(5):
                    try:
                        args += (path, )
                        for img in plot_func(*args):
                            os.remove(img)
                            plt.clf()
                        ok = True
                        break
                    except TypeError as e:
                        # known issue: macho CFG generation is not well supported
                        if "NoneType" in str(e) and path.endswith(".macho"):
                            ok = True
                            break
                        pass
                self.assertTrue(ok)
        NOT_EXE = os.path.join(os.path.dirname(__file__), "__init__.py")
        self.assertRaises(TypeError, plot_func, NOT_EXE)


class TestPlotOptions(TestCase):
    def test_diff_plot_function(self):
        exe = tuple([path for i, path in enumerate(iter_files()) if i < 2])
        self.assertRaises(ValueError, diff, exe[0], exe[1])
    
    def test_entropy_plot_function(self):
        self.assertRaises(ValueError, entropy)
        for path in iter_files():
            print(f"plotting entropy of {path} (sublabel='size-ep-ent',scale=True,target='test.exe')...")
            entropy(path, sublabel="size-ep-ent", scale=True, target="test")
        print(f"plotting entropy of {path}.exe and {path}.elf (labels=['PE', lambda x:'ELF'],sublabel='size-ep-ent',"
              "scale=True)...")
        path = os.path.join(os.path.dirname(__file__), "hello")
        for img in entropy(f"{path}.exe", f"{path}.elf", labels=["PE", lambda x: "ELF"], sublabel="size-ep-ent",
                           scale=True):
            os.remove(img)
            plt.clf()
        g = cycle(iter_files())
        for k in ["title", "legend", "label", "entrypoint"]:
            path, kw = next(g), {(k := f'no_{k}'): True}
            print(f"plotting entropy of {path} ({k}=True)...")
            for img in entropy(path, **kw):
                os.remove(img)
                plt.clf()
    
    def test_entropy_sections(self):
        for path in iter_files():
            sections = data(path)['sections']
            # zones shall be sorted, including <undef> ones
            starts = [s[0] for s in sections]
            self.assertEqual(starts, sorted(starts))
        # .bss does not occupy any space in an ELF file, hence .comment (offset 0x3010) shall not be shifted, except by the
        #  minimum widths of .data and .bss
        d = data(os.path.join(os.path.dirname(__file__), "hello.elf"))
        start = [s[0] for s in d['sections'] if s[2] == ".comment"][0]
        self.assertLessEqual(abs(start - 0x3010 * 2048 // d['size']), 2 * MIN_ZONE_WIDTH)
    
    def test_entropy_section_names(self):
        path = os.path.join(os.path.dirname(__file__), "hello")
        # with a large overlay, sections are squeezed on the left of the plot (see issue #3)
        with TemporaryDirectory() as tmp:
            large = os.path.join(tmp, "large.exe")
            with open(f"{path}.exe", 'rb') as src, open(large, 'wb') as dst:
                dst.write(src.read() + 3000000 * b"\0")
            for files in [(f"{path}.elf", ), (f"{path}.exe", ), (large, ), (f"{path}.exe", f"{path}.elf", large)]:
                # call the undecorated function to keep the figure open
                entropy.__wrapped__(*files, **configure_fonts())
                fig = plt.gcf()
                fig.canvas.draw()
                boxes = []
                for ax in fig.axes:
                    for t in ax.texts:
                        if t.get_text().startswith((".", "<")):
                            boxes.append((t.get_text(), t.get_window_extent()))
                    self.assertNotIn("Header", [t.get_text() for t in ax.texts])
                plt.close(fig)
                names = [name for name, _ in boxes]
                for f in files:
                    for s in data(f)['sections']:
                        if s[2].startswith("."):
                            self.assertIn(s[2], names)
                for i, (name1, b1) in enumerate(boxes):
                    for name2, b2 in boxes[i+1:]:
                        dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                        dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                        # bounding boxes include some blank space, hence rows may slightly overlap vertically
                        self.assertFalse(dx > 0 and dy > .25 * min(b1.height, b2.height), f"{name1} overlaps {name2}")
    
    def test_entropy_names_placement(self):
        # when there is not enough space, <undef> zones then the narrowest sections are left out
        names = [(5, 6, 1, ".a"), (5, 6, 3, ".b"), (5, 6, 9, "<undef>")]
        self.assertEqual(_place_names(names, 0, 5), {})
        self.assertEqual(_place_names(names, 0, 10), {0: (True, False, 5), 1: (False, False, 5)})
        names = [(5, 6, i, f".{i}") for i in range(10)]
        placed = _place_names(names, 0, 12)
        self.assertTrue(0 < len(placed) < 10)
        self.assertEqual(set(placed), set(range(10 - len(placed), 10)))
    
    def test_entropy_names_lines(self):
        # many sections squeezed at different places of the plot
        names = [(a + i, 40 + 13 * i % 50, 1 + i % 4, f".{a}{i}") for a in [0, 400, 990] for i in range(9)]
        placed = _place_names(names, 0, 1000)
        self.assertEqual(len(placed), len(names))
        for below in [False, True]:
            side = [(i, outer, x) for i, (b, outer, x) in sorted(placed.items()) if b == below]
            # names in the order of their sections means that lines do not cross each other
            self.assertEqual([x for _, _, x in side], sorted(x for _, _, x in side))
            for i, outer1, x1 in side:
                self.assertTrue(names[i][1] / 2 - 1e-6 <= x1 <= 1000 - names[i][1] / 2 + 1e-6)
                for j, outer2, x2 in side:
                    if i != j and outer1 == outer2:
                        self.assertGreaterEqual(abs(x1 - x2) + 1e-6, (names[i][1] + names[j][1]) / 2)
                    # lines to the outer row do not go through a name of the inner row
                    elif outer1 and not outer2:
                        self.assertGreaterEqual(abs(x1 - x2) + 1e-6, names[j][1] / 2)
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_layout(self):
        from exeplot.plots.graph import _layout, _spread, _text_size
        # large graph (see issue #1)
        n = 3000
        edges = [(i, i + 1) for i in range(n - 1)] + [(i, i // 2) for i in range(n)]
        positions = _spread(_layout([(.08, .08)] * n, edges, "sfdp", overlap="true", K=".3")[0], .08)
        self.assertEqual(len(positions), n)
        points = sorted(positions)
        for i, (x1, y1) in enumerate(points):
            for x2, y2 in points[i+1:]:
                if x2 - x1 >= .08:
                    break
                self.assertGreater((x1 - x2) ** 2 + (y1 - y2) ** 2, .07 ** 2)
        # nodes at the same position or aligned
        self.assertEqual(len(set(_spread([(0, 0)] * 10, .08))), 10)
        self.assertEqual(len(set(_spread([(i, 0) for i in range(10)], .08))), 10)
        # small graph ; boxes shall not overlap
        sizes = [_text_size([f"function_{i}" * (1 + i % 3), f"0x{i:x}"], 8) for i in range(50)]
        edges = [(i, i // 3) for i in range(50)]
        positions, paths = _layout(sizes, edges)
        self.assertEqual(len(positions), 50)
        self.assertEqual(set(paths), set(edges))
        for i, ((x1, y1), (w1, h1)) in enumerate(zip(positions, sizes)):
            for (x2, y2), (w2, h2) in list(zip(positions, sizes))[i+1:]:
                self.assertTrue(abs(x1 - x2) >= (w1 + w2) / 2 - .01 or abs(y1 - y2) >= (h1 + h2) / 2 - .01)
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_labels(self):
        path = os.path.join(os.path.dirname(__file__), "hello")
        for ext, labelled in [("elf", True), ("exe", False)]:
            # call the undecorated function to keep the figure open
            graph.__wrapped__(f"{path}.{ext}", **configure_fonts())
            fig = plt.gcf()
            fig.canvas.draw()
            texts = [(t, t.get_window_extent()) for t in fig.axes[0].texts]
            plt.close(fig)
            self.assertEqual(len(texts) > 0, labelled)
            for i, (t1, b1) in enumerate(texts):
                for t2, b2 in texts[i+1:]:
                    self.assertFalse(b1.overlaps(b2), f"{t1.get_text()} overlaps {t2.get_text()}")
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_function(self):
        path = os.path.join(os.path.dirname(__file__), "hello.exe")
        with TemporaryDirectory() as tmp:
            # by name, by address, by address of an inner block
            for i, f in enumerate(["_FindPESectionExec", "0x140002400", 0x140002458]):
                img, = graph(path, function=f, img_name=os.path.join(tmp, str(i)))
                self.assertGreater(os.path.getsize(img), 0)
        self.assertRaisesRegex(ValueError, "similar names: .*_FindPESection", graph, path, function="FindPESection")
        self.assertRaisesRegex(ValueError, "no function found", graph, path, function="0x1")
        self.assertRaisesRegex(ValueError, "CFG too large", graph, path, function="_FindPESectionExec", max_nodes=5)
        # the name of the function is in the default filename
        self.assertEqual(graph.__wrapped__(path, function="_FindPESection", **configure_fonts()),
                         "hello_graph__FindPESection")
        texts = [t.get_text() for t in plt.gcf().axes[0].texts]
        plt.close()
        self.assertIn("_FindPESection:", texts)
        self.assertIn("ret", texts)
        # blocks are not split at calls and called functions are named
        graph.__wrapped__(path, function="__tmainCRTStartup", **configure_fonts())
        texts = [t.get_text() for t in plt.gcf().axes[0].texts]
        plt.close()
        calls = [i for i, t in enumerate(texts) if t.startswith("call")]
        self.assertTrue(any(not texts[i+1].endswith(":") for i in calls[:-1]))
        self.assertTrue(any("_pei386_runtime_relocator" in texts[i] for i in calls))
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_function_blocks(self):
        import angr
        from exeplot.plots.graph import _function_blocks
        for arch, code, conditional in [
            # test edi, edi ; je +2 ; xor eax, eax ; ret
            ("amd64", b"\x85\xff\x74\x02\x31\xc0\xc3", ("je", 0x1006, 0x1004)),
            # cbz x0, +8 ; mov x0, #1 ; ret
            ("aarch64", b"\x40\x00\x00\xb4\x20\x00\x80\xd2\xc0\x03\x5f\xd6", ("cbz", 0x1008, 0x1004)),
        ]:
            project = angr.load_shellcode(code, arch, load_address=0x1000)
            project.analyses.CFGFast(normalize=True, function_starts=[0x1000])
            blocks, edges = _function_blocks(project, project.kb.functions[0x1000])
            mnemonic, target, following = conditional
            self.assertEqual(edges[(0x1000, target)], "taken")
            self.assertEqual(edges[(0x1000, following)], "not taken")
            self.assertEqual(edges[(following, target)], "unconditional")
            self.assertTrue(blocks[0x1000][-1].startswith(mnemonic) and blocks[0x1000][-1].endswith(f"loc_{target:x}"))
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_title(self):
        path = os.path.join(os.path.dirname(__file__), "hello.exe")
        for kw, expected in [
            ({}, "Control flow graph of PE: hello.exe"),
            ({'function': "_FindPESection"}, "Control flow graph of PE: hello.exe\nFunction: _FindPESection"),
            ({'no_title': True}, None),
            ({'function': "_FindPESection", 'no_title': True}, None),
        ]:
            graph.__wrapped__(path, **kw, **configure_fonts())
            fig = plt.gcf()
            fig.canvas.draw()
            texts, boxes = [t.get_text() for t in fig.texts], [t.get_window_extent() for t in fig.texts]
            plt.close(fig)
            self.assertEqual(texts, [Binary(path).hash, expected] if expected else [])
            if expected:
                self.assertFalse(boxes[0].overlaps(boxes[1]))
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_max_nodes(self):
        path = os.path.join(os.path.dirname(__file__), "hello.elf")
        self.assertRaisesRegex(ValueError, "CFG too large", graph, path, max_nodes=10)
        for img in graph(path, max_nodes=0):
            os.remove(img)
    
    @skipIf("graph" not in _plots, "the graph extra is not installed")
    def test_graph_angr_logs(self):
        from exeplot.plots.graph import _angr_logs
        angr_logger, logger = logging.getLogger("angr"), logging.getLogger("exeplot")
        level, angr_level = logger.level, angr_logger.level
        try:
            for l, expected in [(logging.INFO, logging.CRITICAL), (logging.DEBUG, angr_level)]:
                logger.setLevel(l)
                with _angr_logs():
                    self.assertEqual(angr_logger.level, expected)
                self.assertEqual(angr_logger.level, angr_level)
        finally:
            logger.setLevel(level)
    
    def test_histogram_plot_function(self):
        path = os.path.join(os.path.dirname(__file__), "hello.exe")
        with open(path, 'rb') as f:
            content = f.read()
        histogram.__wrapped__(path, **configure_fonts())
        bars = plt.gcf().axes[0].patches
        self.assertEqual(len(bars), 256)
        self.assertAlmostEqual(sum(b.get_height() for b in bars), 100)
        self.assertAlmostEqual(bars[0x41].get_height(), 100 * content.count(b"A") / len(content))
        plt.close()
        histogram.__wrapped__(path, n=2, most_common=10, linear=True, **configure_fonts())
        self.assertEqual(len(plt.gcf().axes[0].patches), 10)
        plt.close()
        for kw in [{'n': 4}, {'most_common': 0}]:
            self.assertRaises(ValueError, histogram, path, **kw)
    
    def test_layout_plot_function(self):
        path, rows = os.path.join(os.path.dirname(__file__), "hello"), {}
        for ext in ["elf", "exe", "macho"]:
            rows[ext] = {name: r for name, *r in layout_data(Binary(f"{path}.{ext}"))}
        self.assertEqual(rows['exe']['.text'], [6144, 6136, "R-X"])
        self.assertEqual(rows['exe']['.bss'], [0, 384, "RW-"])
        self.assertEqual(rows['elf']['.bss'], [0, 280, "RW-"])
        self.assertEqual(rows['elf']['.comment'], [37, 0, "---"])
        self.assertEqual(rows['macho']['__TEXT'], [64, 4096, "R-X"])
        with TemporaryDirectory() as tmp:
            # ELF without section, like when packed with UPX: clear e_shoff, then e_shnum and e_shstrndx
            with open(f"{path}.elf", 'rb') as f:
                elf = bytearray(f.read())
            elf[0x28:0x30], elf[0x3c:0x40] = bytes(8), bytes(4)
            with open(packed := os.path.join(tmp, "packed.elf"), 'wb') as f:
                f.write(elf)
            self.assertEqual([r[0] for r in layout_data(Binary(packed))], [f"LOAD #{i}" for i in range(4)])
            # PE whose .text section is empty on disk, writable and executable
            with open(f"{path}.exe", 'rb') as f:
                pe = bytearray(f.read())
            header = pe.index(b".text\0\0\0")
            pe[header+16:header+20], pe[header+36:header+40] = bytes(4), b"\x20\x00\x00\xe0"
            with open(packed := os.path.join(tmp, "packed.exe"), 'wb') as f:
                f.write(pe)
            layout.__wrapped__(packed, **configure_fonts())
            texts = [t.get_text() for t in plt.gcf().axes[0].texts if t.get_color() == "red"]
            plt.close()
            self.assertEqual(texts, ["0B / 6.0KB - writable and executable - empty on disk"])
    
    def test_command_line(self):
        path = os.path.join(os.path.dirname(__file__), "hello.exe")
        with TemporaryDirectory() as tmp:
            for args, filename in [
                (["-o", os.path.join(tmp, "a.svg")], "a.svg"),
                (["-o", os.path.join(tmp, "b"), "--format", "pdf", "--dpi", "50"], "b.pdf"),
                (["-o", os.path.join(tmp, "sub", "c.d")], os.path.join("sub", "c.d.png")),
            ]:
                with patch("sys.argv", ["exeplot", "pie", path] + args):
                    main()
                self.assertTrue(os.path.isfile(os.path.join(tmp, filename)))
        # errors are displayed without traceback, unless in verbose mode
        level = logging.getLogger("exeplot").level
        try:
            with patch("sys.argv", ["exeplot", "pie", __file__]), patch("sys.stderr", new_callable=StringIO) as stderr:
                with self.assertRaises(SystemExit) as cm:
                    main()
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("error: Not an executable", stderr.getvalue())
            with patch("sys.argv", ["exeplot", "-v", "pie", __file__]):
                self.assertRaises(TypeError, main)
        finally:
            logging.getLogger("exeplot").setLevel(level)
    
    def test_pie_plot_function(self):
        for path in iter_files():
            print(f"plotting pie of {path} (donut=True)...")
            for img in pie(path, donut=True):
                os.remove(img)
                plt.clf()
        g = cycle(iter_files())
        for k in ["title", "legend", "label"]:
            path, kw = next(g), {(k := f'no_{k}'): True}
            print(f"plotting pie of {path} ({k}=True)...")
            for img in pie(path, **kw):
                os.remove(img)
                plt.clf()


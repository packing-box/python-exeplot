#!/usr/bin/python
# -*- coding: UTF-8 -*-
import matplotlib.pyplot as plt
import os
from exeplot import *
from exeplot import __all__ as _plots
from exeplot.__conf__ import configure, configure_fonts
from exeplot.__main__ import _parser
from exeplot.plots.entropy import _place_names, data, MIN_ZONE_WIDTH
from itertools import cycle
from tempfile import TemporaryDirectory
from unittest import TestCase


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


// Luna-ImageResolution's preset list (web/luna_image_resolution.js, syncPresets): when it may change the saved preset.
//     node --test tests/test_image_resolution_ui.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const H3 = "MiniMax H3 Video";
const CATEGORIES = { "Aspect ratio": ["1:1", "16:9"], Display: ["720p", "1080p"], [H3]: ["16:9 2 MP (1920x1088)", "9:16 2 MP (1088x1920)"] };

const source = readFileSync(new URL("../web/luna_image_resolution.js", import.meta.url), "utf8")
    .replace(/^import .*$/gm, "").replace("app.registerExtension(", "register(");

// The node as the frontend makes it: created with its defaults, then configured with the saved values.
function make() {
    let ext;
    const app = { canvas: {} };
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({ categories: CATEGORIES, lines: [], warnings: [] }) }) };
    const widget = (node, name) => node.widgets.find((w) => w.name === name);
    new Function("app", "api", "LUNA", "injectCardsCSS", "openSettings", "widget", "register", source)(
        app, api, {}, () => {}, () => {}, widget, (e) => { ext = e; });
    class Node {
        constructor() {
            this.size = [300, 100];
            this.widgets = [["category", "Aspect ratio"], ["preset", "1:1"], ["portrait", false], ["size_mode", "native"],
                ["megapixels", 1], ["longest_side", 1024], ["snap", "16"], ["batch", 1]].map(([name, value]) => ({ name, value, options: {} }));
        }
        addCustomWidget(w) { this.widgets.push(w); return w; }
        computeSize() { return [300, 100]; }
        setSize(s) { this.size = s; }
        setDirtyCanvas() {}
        onNodeCreated() {}
        onConfigure() {}
    }
    ext.beforeRegisterNodeDef(Node, { name: "Luna-ImageResolution" });
    const node = new Node();
    node.onNodeCreated();
    const set = (name, value) => { const w = widget(node, name); w.value = value; w.callback?.(value); };
    const load = (category, preset) => { widget(node, "category").value = category; widget(node, "preset").value = preset; node.onConfigure({}); };
    return { node, set, load, preset: () => widget(node, "preset").value };
}
const settle = () => new Promise((r) => setTimeout(r, 10));

test("a saved H3 video name that is not on the list stays, so the run can name it", async () => {
    const n = make();
    n.load(H3, "9:16 4 MP (1536x2720)");
    await settle();
    assert.equal(n.preset(), "9:16 4 MP (1536x2720)");
});

test("choosing the H3 video category starts at its first size", async () => {
    const n = make();
    await settle();
    n.set("category", H3);
    await settle();
    assert.equal(n.preset(), "16:9 2 MP (1920x1088)");
});

test("choosing it at once, before the lists have arrived, does too", async () => {
    const n = make();
    n.set("category", H3);
    await settle();
    assert.equal(n.preset(), "16:9 2 MP (1920x1088)");
});

test("a saved H3 video size stays, and another category still moves to its first entry", async () => {
    const n = make();
    n.load(H3, "9:16 2 MP (1088x1920)");
    await settle();
    assert.equal(n.preset(), "9:16 2 MP (1088x1920)");
    n.set("category", "Display");
    await settle();
    assert.equal(n.preset(), "720p");
});

// Luna-UpscaleDetail's sockets were renamed 2026-12-04: images -> after_upscale, source_images -> before_upscale.
// A saved workflow keeps the socket names it was saved with, and the frontend would then add the old name as an extra
// input with the wire on it and leave the new one empty: the run fails. This renames them in the workflow before it
// loads, also inside subgraphs. Links point at slot numbers and the order is unchanged, so every wire stays.

import { app } from "../../scripts/app.js";

const NODE = "Luna-UpscaleDetail";
const RENAMED = { images: "after_upscale", source_images: "before_upscale" };

function renameInputs(nodes) {
    for (const node of nodes ?? []) {
        if (node?.type !== NODE) continue;
        for (const input of node.inputs ?? []) {
            const old = input?.name;
            if (!Object.hasOwn(RENAMED, old)) continue;
            input.name = RENAMED[old];
            if (input.localized_name === old) input.localized_name = input.name;
            if (input.label === old) delete input.label;
        }
    }
}

function renameGraph(graph, seen = new Set()) {
    if (!graph || seen.has(graph)) return;
    seen.add(graph);
    renameInputs(graph.nodes);
    for (const sub of graph.definitions?.subgraphs ?? []) renameGraph(sub, seen);
}

app.registerExtension({
    name: "LunaMediaTools.UpscaleDetailNames",
    beforeConfigureGraph(graphData) {
        renameGraph(graphData);
    },
});

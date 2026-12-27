import { app } from "../../../scripts/app.js";

const id = "H3V100Unified";

function refresh(node) {
    const widgets = node.widgets ?? [];
    const device = widgets.find(w => w.name === "dual_gpu_secondary");
    if (!device) return;
    const hidden = widgets.find(w => w.name === "gpu_mode")?.value !== "Dual";
    device._h3Original ??= {type: device.type, computeSize: device.computeSize};
    // Restoring the combo type can reapply the previous options.hidden value.
    device.type = hidden ? "hidden" : device._h3Original.type;
    device.hidden = hidden;
    device.computeSize = hidden ? () => [0, -4] : device._h3Original.computeSize;
    node.setSize?.(node.computeSize());
    node.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "H3.V100.Unified",
    beforeRegisterNodeDef(type, data) {
        if (data.name !== id) return;
        const configure = type.prototype.configure;
        type.prototype.configure = function(...args) {
            const result = configure?.apply(this, args);
            refresh(this);
            return result;
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== id) return;
        const mode = node.widgets?.find(w => w.name === "gpu_mode");
        if (!mode) return;
        const callback = mode.callback;
        mode.callback = function(...args) {
            const result = callback?.apply(this, args);
            refresh(node);
            return result;
        };
        refresh(node);
    },
});

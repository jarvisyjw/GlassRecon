import argparse
import json
import time
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np
import trimesh
import viser
from PIL import Image


def main():
    parser = argparse.ArgumentParser(
        description="Compare pane meshes and projected laser samples in Viser."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8107)
    args = parser.parse_args()
    root = args.run_dir
    stats = json.loads((root / "results.json").read_text())
    scenes = {"公寓": "c0f5742640", "会议室": "791a5c253d", "Office B": "8a20d62ac0"}
    models = {
        "DA3-LARGE": "da3",
        "Depth Pro 2-L 因果": "unbuffered",
        "Depth Pro 2-L 缓冲": "buffered",
    }

    @lru_cache(maxsize=9)
    def glb(s, m):
        return trimesh.load(root / stats[s]["meshes"][m], process=False).export(file_type="glb")

    @lru_cache(maxsize=18)
    def load(s, k):
        with np.load(root / s / (k + ".npz")) as f:
            return dict(f)

    server = viser.ViserServer(
        host=args.host, port=args.port, label="GlassRecon | Headline 窗格对比"
    )
    server.scene.world_axes.visible = False

    @server.on_client_connect
    def connect(client):
        gui = client.gui
        scene = gui.add_dropdown("场景", options=tuple(scenes))
        model = gui.add_dropdown("重建模型", options=tuple(models))
        first = stats[scenes[scene.value]]
        frame = gui.add_dropdown(
            "留出视角", options=tuple(first["views"]), initial_value=first["start"]
        )
        laser = gui.add_checkbox("激光参考点（绿）", True)
        error = gui.add_checkbox("窗格误差点", True)
        mesh = gui.add_checkbox("显示网格", True)
        reset = gui.add_button("回到所选窗格")
        note = gui.add_markdown("")
        panel = gui.add_image(
            np.zeros((2, 2, 3), dtype="uint8"), label="固定评估相机 · 窗格误差", format="png"
        )
        gui.add_markdown(
            "红色偏远，蓝色偏近。白色为 0，颜色在 ±20 cm 饱和。"
            "只在三组都有网格和激光深度的窗格像素上着色。"
        )
        table = ["| 窗格 MAE (cm) | DA3 | 因果 | 缓冲 |", "|---|---:|---:|---:|"]
        for label, sid in scenes.items():
            table.append(
                "| "
                + label
                + " | "
                + " | ".join(
                    f"{100 * stats[sid]['metrics'][m]['common_pane']['mae_m']:.2f}"
                    for m in models.values()
                )
                + " |"
            )
        gui.add_markdown("\n".join(table))
        state = {}
        lock = RLock()

        def refresh(aim=False):
            with lock, client.atomic():
                sid = scenes[scene.value]
                s = stats[sid]
                m = models[model.value]
                view_changed = state.get("scene") != sid
                if view_changed:
                    frame.options = tuple(s["views"])
                    frame.value = s["start"]
                key = frame.value
                if key not in s["views"]:
                    return
                data = load(sid, key)
                if (sid, m) != state.get("model"):
                    state["mesh"] = client.scene.add_glb(
                        "/reconstruction", glb(sid, m), visible=mesh.value
                    )
                    state["model"] = (sid, m)
                state["mesh"].visible = mesh.value
                if (sid, key, m) != state.get("layers"):
                    state["laser"] = client.scene.add_point_cloud(
                        "/laser",
                        data["laser"],
                        colors=(50, 255, 90),
                        point_size=0.004,
                        precision="float32",
                    )
                    state["err"] = client.scene.add_point_cloud(
                        "/error",
                        data[m + "_points"],
                        colors=data[m + "_colors"],
                        point_size=0.009,
                        precision="float32",
                    )
                    rgb = Image.fromarray(data[m + "_panel"])
                    panel.image = np.array(
                        rgb.resize((rgb.width * 3, rgb.height * 3), Image.Resampling.NEAREST)
                    )
                    v = s["views"][key]
                    note.content = (
                        f"当前视角 **{v['mae'][m]:.2f} cm** · 共有 **{v['shared']}** 个可比窗格像素"
                    )
                    state["layers"] = (sid, key, m)
                state["laser"].visible = laser.value
                state["err"].visible = error.value
                if aim or view_changed or key != state.get("frame"):
                    pose = data["pose"]
                    client.camera.up_direction = tuple(-pose[:3, 1])
                    client.camera.position = tuple(pose[:3, 3])
                    client.camera.look_at = tuple(np.median(data["laser"], axis=0))
                    client.camera.fov = float(np.deg2rad(23))
                state.update(scene=sid, frame=key)

        for h in [scene, model, frame, laser, error, mesh]:
            h.on_update(lambda _: refresh())
        reset.on_click(lambda _: refresh(True))
        refresh(True)

    while True:
        time.sleep(10)


if __name__ == "__main__":
    main()

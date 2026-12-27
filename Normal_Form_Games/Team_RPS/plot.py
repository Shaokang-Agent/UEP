import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import torch

def print_exploitability():
    UEP_names = ["UEP_warm", "UEP"]
    sp_names = ["FSP"]
    fxp_psro_names = ["PSRO_uniform", "PSRO_uniform_warm", "FXP"]

    markers_lines = {
        "UEP": '*--',
        "UEP_warm": '^--',
        "FXP": "s--",
        "PSRO_uniform": "x--",
        "PSRO_uniform_warm": "x:",
        "FSP": "--",
    }

    legend_name = {
        "UEP": 'UEP (Reset)',
        "UEP_warm": 'UEP (Ours)',
        "FXP": "FXP",
        "PSRO_uniform": "PSRO_Uniform (Reset)",
        "PSRO_uniform_warm": "PSRO_Uniform",
        "FSP": "FSP",
    }

    colors = {
        "UEP": 'blue',
        "UEP_warm": 'red',
        "FXP": "green",
        "PSRO_uniform": "purple",
        "PSRO_uniform_warm": "brown",
        "FSP": "orange",
    }

    plt.cla()
    plt.figure(figsize=(8, 6.5))

    for i, name in enumerate(UEP_names):
        print(name)
        data = torch.load(f"models/{name}_meta.pt")
        end_point = data["end_point"]
        expl = np.stack(data["q"], 1)
        expl = np.sum(expl, 0)
        x = np.array(end_point[:-1])
        x = x[:(x < 900).sum() + 1]
        if x[-1] > 1000:
            x[-1] = 1000
        x = np.concatenate([[0], x])
        print(x)
        y = expl[x]
        print("expl=", y[-1], "expl point=")
        for _x, _y in zip(x, y):
            print(f"({_x}, {np.round(_y, 2)})", end=" ")
        print()
        print()
        plt.plot(x, y, markers_lines[name], color=colors[name], label=legend_name[name], linewidth=2)

    for i, name in enumerate(sp_names):
        data = torch.load(f"models/{name}.pt")
        T = data["T"]
        expl = np.stack(data["q"], 1)
        expl = np.sum(expl, 0)
        if T < 1000:
            expl = np.concatenate([expl, expl[-1] * np.ones(1000 - T)])
        print(name, T, f"expl={expl[-1]}")
        plt.plot(expl, markers_lines[name], color=colors[name], label=legend_name[name])

    for i, name in enumerate(fxp_psro_names):
        print(name)
        data = torch.load(f"models/{name}_meta.pt")
        end_point = data["end_point"]
        expl = np.stack(data["q"], 1)
        expl = np.sum(expl, 0)
        x = np.array(end_point[:-1])
        x = x[:(x < 900).sum() + 1]
        if x[-1] > 1000:
            x[-1] = 1000
        x = np.concatenate([[0], x])
        print(x)
        y = expl[x]
        print("expl=", y[-1], "expl point=")
        for _x, _y in zip(x, y):
            print(f"({_x}, {np.round(_y, 2)})", end=" ")
        print()
        print()
        plt.plot(x, y, markers_lines[name], color=colors[name], label=legend_name[name])

    plt.legend(prop={'size': 18})
    plt.tick_params(labelsize=23)
    plt.ylim([-0.1, 1.1])
    plt.xlim([0, 1000])
    plt.title("Team RPS", fontsize=23)
    plt.xlabel("Episodes", fontsize=23)
    plt.ylabel("Exploitability", fontsize=23)
    plt.tight_layout()
    plt.savefig("figs/team_rps_exploitability.pdf")


if __name__ == "__main__":
    if not os.path.exists("figs"):
        os.makedirs("figs")

    print_exploitability()

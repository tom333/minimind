"""
Croissance : agrandir un modèle entraîné (largeur, profondeur) sans changer ce qu'il calcule.

Pourquoi. Dans nos essais partis de zéro, la loss s'écrit  socle + terme poids + terme tokens,  et le terme tokens ne
dépend pas de la taille du modèle. Les mises à jour qu'il demande coûtent donc moins cher sur un petit modèle. Reste à
savoir si ce que le petit a appris sert au grand : c'est ce que mesure l'étude croissance.yaml.

Comment. Les poids du petit modèle occupent le coin de chaque matrice du grand.
  - dimensions ajoutées au flux résiduel : nulles au départ (embedding complété par des zéros, rien n'y écrit) ;
  - ce qui LIT ces dimensions (colonnes ajoutées de q, k, v, gate, up) : aléatoire, sinon aucun gradient n'y arriverait ;
  - neurones et têtes ajoutés : entrée aléatoire, sortie nulle ;
  - blocs ajoutés : aléatoires, sortie nulle (o_proj et down_proj à zéro) ;
  - gains des normes : multipliés par sqrt(largeur du petit / largeur du grand), la moyenne des carrés portant sur
    plus de dimensions.
La largeur d'une tête et le nombre de têtes Q par tête K/V doivent rester les mêmes (positions par rotation, GQA).
L'égalité est exacte au terme epsilon des normes près (il pèse 1,5 à 2 fois plus après l'élargissement) : écart
relatif des scores de l'ordre de 1e-6 sur un modèle entraîné, vérifié à chaque appel.

Usage :
  python croissance.py ../out/etude_x/x-t1_384.pth --tokenizer ../dataset/fr_en/tokenizer_fr65_16k \
      --source hidden_size=384,num_hidden_layers=8,num_attention_heads=4,num_key_value_heads=2 \
      --cible hidden_size=768,num_attention_heads=8,num_key_value_heads=4 --nom g21-71
  (--cible ne liste que ce qui change ; puis --from_weight g21-71 --from_dir ../out/croissance et la forme cible)
"""

import argparse
import os
import sys

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

READERS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
)  # lisent le flux résiduel
WRITERS = ("o_proj", "down_proj")  # y écrivent


def grow(small, src, dst, positions=None, seed=0):
    """État (float32) d'un modèle de forme `dst` qui calcule la même fonction que `small`, de forme `src`.
    positions[i] = place du bloc i du petit modèle dans le grand (défaut : les mêmes places, blocs ajoutés à la fin)."""
    from model.model_minimind import MiniMindForCausalLM

    assert src.head_dim == dst.head_dim, "la largeur d'une tête doit rester la même"
    assert (
        src.num_attention_heads // src.num_key_value_heads
        == dst.num_attention_heads // dst.num_key_value_heads
    )
    positions = list(range(src.num_hidden_layers)) if positions is None else positions
    assert (
        len(positions) == src.num_hidden_layers
        and max(positions) < dst.num_hidden_layers
    )
    torch.manual_seed(seed)
    big = {
        k: v.clone().float() for k, v in MiniMindForCausalLM(dst).state_dict().items()
    }  # tirage de départ
    gain = (src.hidden_size / dst.hidden_size) ** 0.5

    def corner(key, value, fill=None):
        if fill is not None:
            big[key].fill_(fill)
        big[key][tuple(slice(n) for n in value.shape)] = value

    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        corner(key, small[key].float(), fill=0.0)
    corner("model.norm.weight", small["model.norm.weight"].float() * gain, fill=1.0)
    old_place = {new: old for old, new in enumerate(positions)}
    for key in big:
        if ".layers." not in key:
            continue
        layer, name = int(key.split(".")[2]), key.split(".", 3)[3]
        matrix = name.split(".")[-2]
        if (
            layer not in old_place
        ):  # bloc ajouté : il ne change rien tant que ses sorties sont nulles
            if matrix in WRITERS:
                big[key].zero_()
            continue
        value = small[f"model.layers.{old_place[layer]}.{name}"].float()
        if "layernorm" in name:
            corner(key, value * gain, fill=1.0)
        elif matrix in WRITERS:
            corner(key, value, fill=0.0)
        else:  # lecteurs (le reste garde son tirage aléatoire) et normes des têtes (même forme)
            corner(key, value)
    return big


def shape(text):
    return {k: int(v) for k, v in (item.split("=") for item in text.split(",") if item)}


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("poids", help="poids du petit modèle (.pth)")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument(
        "--source",
        type=shape,
        required=True,
        help="forme du petit modèle, ex. hidden_size=384,num_hidden_layers=8",
    )
    parser.add_argument(
        "--cible", type=shape, required=True, help="ce qui change dans le grand modèle"
    )
    parser.add_argument(
        "--positions",
        default="",
        help="place de chaque bloc du petit dans le grand, ex. 0,1,2,3,6,7,8,9",
    )
    parser.add_argument("--nom", required=True)
    parser.add_argument("--sortie", default="../out/croissance")
    args = parser.parse_args()

    vocab = len(AutoTokenizer.from_pretrained(args.tokenizer))
    src = MiniMindConfig(vocab_size=vocab, **args.source)
    dst = MiniMindConfig(vocab_size=vocab, **{**args.source, **args.cible})
    small = torch.load(args.poids, map_location="cpu")
    big = grow(
        small,
        src,
        dst,
        [int(p) for p in args.positions.split(",")] if args.positions else None,
    )

    # vérification : mêmes scores avant et après, sur des tokens tirés au hasard
    before, after = (
        MiniMindForCausalLM(src).float().eval(),
        MiniMindForCausalLM(dst).float().eval(),
    )
    before.load_state_dict({k: v.float() for k, v in small.items()})
    after.load_state_dict(big)
    ids = torch.randint(0, vocab, (2, 128))
    with torch.no_grad():
        ref, out = before(ids).logits, after(ids).logits
    gap = ((out - ref).abs().max() / ref.abs().max()).item()
    assert gap < 1e-3, (
        f"la croissance change la fonction du modèle (écart relatif {gap:.2e})"
    )
    os.makedirs(args.sortie, exist_ok=True)
    path = os.path.join(args.sortie, f"{args.nom}_{dst.hidden_size}.pth")
    torch.save({k: v.half() for k, v in big.items()}, path)
    count = lambda model: sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"{path} : {count(before):.1f}M → {count(after):.1f}M paramètres, écart relatif des scores {gap:.1e}"
    )

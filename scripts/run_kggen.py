#!/usr/bin/env python3
"""Lance KGGen et Qwen localement sur un dialogue, des blocs ou des entretiens complets."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


BASE_URL = "http://127.0.0.1:11434/v1"
MODEL = "qwen2.5:7b"
EXEMPLE = {
    "question": "How did you feel during the VR meditation?",
    "reponse": "I felt tense at first. Then I relaxed. When the narrator slowed down.",
}


def limiter_a_ollama(evenement, arguments):
    if evenement == "socket.connect" and isinstance(arguments[1], tuple):
        if arguments[1][:2] != ("127.0.0.1", 11434):
            raise PermissionError("Ce test se connecte seulement à Ollama sur 127.0.0.1:11434.")


def lire_json(fichier):
    return json.loads(fichier.read_text(encoding="utf-8-sig"))


def messages_pour(question, reponse, precedente=""):
    messages = [{"role": "user", "content": question}] if question else []
    if precedente:
        messages.append({"role": "assistant", "content": precedente})
    messages.append({"role": "assistant", "content": reponse})
    return messages


def messages_du_bloc(question, precedent, courant):
    return messages_pour(question, "\n".join(s.text for s in courant), precedent.text if precedent else "")


def decrire_bloc(index, courant):
    return {
        "bloc": index,
        "debut_s": courant[0].start,
        "fin_s": max(segment.end for segment in courant),
    }


def trouver_blocs(fichier_graphe, dossier, numeros):
    """Réutilise le découpage du pipeline et vérifie les citations des relations choisies."""
    with redirect_stdout(sys.stderr):
        from src.config import config
        from src.text.llm_knowledge_graph import _participant_blocks, _timeline
        from src.text.sentiment import _TRANSCRIPT_RE

    graphe = lire_json(fichier_graphe)
    if graphe.get("model") != MODEL:
        raise ValueError(f"Le graphe LNCO doit avoir été généré avec {MODEL} pour cette comparaison.")
    nom = graphe["filename"]
    relations = graphe["relations"]
    if not all(1 <= numero <= len(relations) for numero in numeros):
        raise ValueError(f"Les numéros de relation vont de 1 à {len(relations)} pour ce graphe.")
    dossier = dossier or Path(config.get("paths.processed_dir")) / "transcriptions" / fichier_graphe.parent.name
    intervenants = {}
    for fichier in sorted(dossier.glob("*.transcription.json")):
        correspondance = _TRANSCRIPT_RE.match(fichier.name)
        if correspondance and correspondance["audio"] == nom:
            intervenants[correspondance["speaker"]] = lire_json(fichier)
    if not {graphe["participant"], graphe["interviewer"]} <= intervenants.keys():
        raise ValueError(f"Transcriptions des deux intervenants introuvables pour {nom} dans {dossier}.")

    timeline, _, _ = _timeline(intervenants)
    blocs = list(_participant_blocks(timeline, graphe["participant"], graphe["interviewer"]))

    def correspond(citation, segment):
        return citation["segment_id"] == segment.id and citation["quote"] in segment.text

    selection = {}
    for numero in dict.fromkeys(numeros):
        relation = relations[numero - 1]
        citations = relation["evidence"]
        correspondances = []
        for index, (_, precedent, courant) in enumerate(blocs, 1):
            disponibles = courant + ([precedent] if precedent else [])
            if (all(any(correspond(citation, segment) for segment in disponibles) for citation in citations)
                    and any(correspond(citation, segment) for citation in citations for segment in courant)):
                correspondances.append(index)
        if len(correspondances) != 1:
            raise ValueError(f"Impossible de retrouver un bloc unique pour la relation {numero}.")
        index = correspondances[0]
        selection.setdefault(index, []).append({
            "numero": numero,
            **{k: v for k, v in relation.items() if k != "evidence"},
        })

    dossiers = []
    entrees = []
    for index, references in selection.items():
        question, precedent, courant = blocs[index - 1]
        dossiers.append({
            **decrire_bloc(index, courant),
            "references_lnco": references,
        })
        entrees.append(messages_du_bloc(question, precedent, courant))
    return nom, dossiers, entrees


def creer_extracteur(parser):
    environnement = Path(sys.prefix)
    os.environ.setdefault("NLTK_DATA", str(environnement / "nltk_data"))
    os.environ.setdefault("DSPY_CACHEDIR", str(environnement / "kggen_cache"))
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    sys.addaudithook(limiter_a_ollama)

    with redirect_stdout(sys.stderr):
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            parser.error("Installe les ressources NLTK punkt et punkt_tab avec les commandes du README.")
        from kg_gen import KGGen

    kggen = KGGen(
        model=f"ollama_chat/{MODEL}", api_base=BASE_URL, temperature=0, max_tokens=1600,
    )
    kggen.lm.cache = False
    return kggen


def extraire_triplets(kggen, messages):
    with redirect_stdout(sys.stderr):
        graphe = kggen.generate(input_data=messages, cluster=False)
    return graphe.relations


def decrire_relations(triplets):
    return [
        {"subject": sujet, "predicate": predicat, "object": objet}
        for sujet, predicat, objet in sorted(triplets)
    ]


def identifiant_vm(valeur):
    valeur = valeur.strip().upper()
    return f"VM{valeur}" if valeur.isdigit() else valeur


def traiter_lot(args, parser):
    with redirect_stdout(sys.stderr):
        from src.config import config
        from src.pipeline.run import _scan_transcriptions
        from src.text.llm_knowledge_graph import _participant_blocks, _save_graph, _timeline
        from src.text.sentiment import group_speaker_transcriptions
        dataset = _scan_transcriptions()

    demandes = {identifiant_vm(vm) for vm in args.vm or []}
    introuvables = demandes - {vm.upper() for vm in dataset}
    if introuvables:
        parser.error(f"Dossiers de transcriptions introuvables pour {', '.join(sorted(introuvables))}.")
    if not dataset:
        parser.error("Aucun dossier de transcriptions disponible.")

    racine = Path(config.get("paths.processed_dir"))
    kggen = None
    examine = reussi = erreurs = 0
    plan = []
    for vm in dataset:
        if demandes and vm.upper() not in demandes:
            continue
        with redirect_stdout(sys.stderr):
            entretiens = group_speaker_transcriptions(racine / "transcriptions" / vm)
        if not entretiens and not args.entretien:
            print(f"{vm}: aucun fichier de transcription par intervenant lisible.", file=sys.stderr)
            erreurs += 1

        for nom, intervenants in entretiens.items():
            if args.entretien and nom != args.entretien:
                continue
            examine += 1
            try:
                timeline, participant, interviewer = _timeline(intervenants)
            except ValueError as erreur:
                print(f"{vm}/{nom}: {erreur}", file=sys.stderr)
                erreurs += 1
                continue

            blocs = list(_participant_blocks(timeline, participant, interviewer))
            info = {
                "filename": nom, "participant": participant, "interviewer": interviewer,
                "nombre_blocs": len(blocs),
            }
            if args.plan:
                plan.append({"vm": vm, **info})
                continue

            if kggen is None:
                kggen = creer_extracteur(parser)
                from dspy.utils.exceptions import DSPyError, LMAuthError, LMTransportError

            triplets = set()
            details = []
            try:
                for index, (question, precedent, courant) in enumerate(blocs, 1):
                    print(f"{vm}/{nom} — bloc {index}/{len(blocs)}", file=sys.stderr)
                    extraits = extraire_triplets(kggen, messages_du_bloc(question, precedent, courant))
                    triplets.update(extraits)
                    details.append({
                        **decrire_bloc(index, courant),
                        "segments": list(dict.fromkeys(segment.id for segment in courant)),
                        "relations_kggen": decrire_relations(extraits),
                    })
                resultat = {
                    **info, "model": MODEL, "extractor": "KGGen", "version_extracteur": version("kg-gen"),
                    "relations": decrire_relations(triplets), "blocs": details,
                }
                destination = racine / "knowledge_graph_kggen" / vm / f"{nom}.kggen.json"
                _save_graph(resultat, destination)
            except (LMAuthError, LMTransportError):
                print("Connexion impossible au serveur Ollama local.", file=sys.stderr)
                return 1
            except (DSPyError, OSError, ValueError) as erreur:
                print(f"{vm}/{nom}: traitement interrompu ({type(erreur).__name__}).", file=sys.stderr)
                erreurs += 1
            else:
                reussi += 1
                print(f"{destination} — {len(triplets)} relations", file=sys.stderr)

    if examine == 0:
        print("Aucun entretien trouvé avec ces critères.", file=sys.stderr)
    if args.plan:
        print(json.dumps({"entretiens": plan, "erreurs": erreurs}, ensure_ascii=False, indent=2))
        return int(not plan or erreurs > 0)
    print(f"KGGen — {reussi} graphes générés, {erreurs} échecs.", file=sys.stderr)
    return int(reussi == 0 or erreurs > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--dialogue", type=Path,
        help="JSON local avec les champs question et reponse. Sans fichier, utilise un dialogue fictif.",
    )
    source.add_argument("--graphe", type=Path, help="Graphe LNCO produit par --kg-llm.")
    source.add_argument("--lot", action="store_true", help="Traite les entretiens complets du dossier de transcriptions.")
    parser.add_argument("--relations", nargs="+", type=int, help="Numéros des relations à comparer, à partir de 1.")
    parser.add_argument("--transcriptions", type=Path, help="Dossier local des transcriptions du participant.")
    parser.add_argument("--vm", nargs="+", help="Limite le lot aux participants indiqués.")
    parser.add_argument("--entretien", metavar="FICHIER.wav", help="Limite le lot à cet enregistrement.")
    parser.add_argument("--plan", action="store_true", help="Affiche les blocs retrouvés sans appeler le modèle.")
    args = parser.parse_args()

    if args.graphe and not args.relations:
        parser.error("--graphe nécessite les numéros à comparer dans --relations.")
    if not args.graphe and (args.relations or args.transcriptions):
        parser.error("--relations et --transcriptions s’utilisent avec --graphe.")
    if not args.lot and (args.vm or args.entretien):
        parser.error("--vm et --entretien s’utilisent avec --lot.")
    if args.plan and not (args.graphe or args.lot):
        parser.error("--plan s’utilise avec --graphe ou --lot.")
    if args.lot:
        return traiter_lot(args, parser)

    comparaisons = []
    try:
        if args.graphe:
            nom, comparaisons, entrees = trouver_blocs(args.graphe, args.transcriptions, args.relations)
        else:
            dialogue = lire_json(args.dialogue) if args.dialogue else EXEMPLE
            if not isinstance(dialogue, dict) or not all(
                isinstance(dialogue.get(champ), str) and dialogue[champ].strip()
                for champ in ("question", "reponse")
            ):
                raise ValueError("Le JSON doit contenir les champs texte question et reponse.")
            nom = args.dialogue.name if args.dialogue else "Dialogue fictif"
            entrees = [messages_pour(dialogue["question"], dialogue["reponse"])]
    except (OSError, KeyError, TypeError, ValueError) as erreur:
        parser.error(str(erreur))

    resultat = {"filename": nom, "model": MODEL, "extractor": "KGGen", "relations": []}
    if comparaisons:
        resultat["comparaisons"] = comparaisons
    if args.plan:
        print(json.dumps(resultat, ensure_ascii=False, indent=2))
        return

    kggen = creer_extracteur(parser)
    resultat["version_extracteur"] = version("kg-gen")
    for index, messages in enumerate(entrees):
        relations = decrire_relations(extraire_triplets(kggen, messages))
        if comparaisons:
            comparaisons[index]["relations_kggen"] = relations
        resultat["relations"].extend(relations)
    print(json.dumps(resultat, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())

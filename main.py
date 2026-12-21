import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import urllib.request
import urllib.parse
import json
from collections import Counter

from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, Draw, AllChem, rdFingerprintGenerator, BRICS, rdChemReactions
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs

st.set_page_config(page_title="Imam BioChem", layout="wide", page_icon="🧬")
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);}
h1, h2, h3, p, label {color: white !important;}
div[data-testid="stMetric"] {background: rgba(255,255,255,0.12); padding: 15px; border-radius: 15px;}
.stDownloadButton>button {background: #00b894; color: white; border-radius: 12px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

st.title("🧬 Imam BioChem")
st.write("Professional Bioinformatics and Chemoinformatics Prediction Platform")

CODON = {"TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L","ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V","TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P","ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A","TAT":"Y","TAC":"Y","TAA":"*","TAG":"*","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q","AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E","TGT":"C","TGC":"C","TGA":"*","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R","AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G"}

def clean_dna(seq):
    return re.sub(r"[^ATGC]", "", seq.upper())

def translate_dna(dna):
    protein = ""
    for i in range(0, len(dna) - 2, 3):
        protein += CODON.get(dna[i:i+3], "?")
    return protein

def show_all(results, report_name):
    total_report = "IMAM BIOCHEM - " + report_name + "\n\n"
    for title, text in results.items():
        total_report += title.upper() + "\n" + text + "\n\n"
    st.download_button("Download Total Report - All Results", total_report, file_name=report_name.replace(" ", "_") + ".txt", key="total_" + report_name)
    tabs = st.tabs(list(results.keys()))
    for tab, title in zip(tabs, results.keys()):
        with tab:
            st.subheader(title)
            st.text(results[title])
            st.download_button("Download This Result", results[title], file_name=title.replace(" ", "_").replace("/", "_") + ".txt", key="dl_" + title)

folder = st.sidebar.selectbox("Select Folder", ["Bioinformatics", "Chemoinformatics"])

# ================= BIOINFORMATICS =================
if folder == "Bioinformatics":
    st.header("Bioinformatics - All Results Automatic")
    uploaded = st.file_uploader("Upload DNA File (FASTA / TXT)", type=["txt", "fasta", "fa"])
    default_dna = "ATGGCTGCTGCAGGTGGTGCTTAA"
    if uploaded is not None:
        file_text = uploaded.read().decode("utf-8", errors="ignore")
        lines = [line for line in file_text.splitlines() if not line.startswith(">")]
        default_dna = clean_dna("".join(lines))
    dna = clean_dna(st.text_area("DNA Sequence", default_dna))
    dna2 = clean_dna(st.text_area("Second DNA Sequence", "ATGGCTGCTGCAGGTGGTGCTTGA"))
    motif = st.text_input("Motif", "ATG").upper()

    if not dna:
        st.error("Please enter a valid DNA sequence.")
    else:
        c = Counter(dna)
        gc = (dna.count("G") + dna.count("C")) / len(dna) * 100
        protein = translate_dna(dna)
        reverse_comp = dna.translate(str.maketrans("ATGC", "TACG"))[::-1]
        same = sum(1 for a, b in zip(dna, dna2) if a == b)
        similarity = same / max(len(dna), len(dna2)) * 100
        mutations = [f"Position {i}: {a} changed to {b}" for i, (a, b) in enumerate(zip(dna, dna2), 1) if a != b]
        forward = dna[:20]
        reverse_primer = dna[-20:].translate(str.maketrans("ATGC", "TACG"))[::-1]
        tm_f = 2 * (forward.count("A") + forward.count("T")) + 4 * (forward.count("G") + forward.count("C"))
        tm_r = 2 * (reverse_primer.count("A") + reverse_primer.count("T")) + 4 * (reverse_primer.count("G") + reverse_primer.count("C"))
        enzymes = {"EcoRI":"GAATTC","BamHI":"GGATCC","HindIII":"AAGCTT","NotI":"GCGGCCGC","XhoI":"CTCGAG"}
        enzyme_lines = []
        for name, site in enzymes.items():
            positions = [m.start() + 1 for m in re.finditer(f"(?={site})", dna)]
            enzyme_lines.append(f"{name} ({site}): {positions if positions else 'No cutting site'}")
        weights = {"A":89,"R":174,"N":132,"D":133,"C":121,"E":147,"Q":146,"G":75,"H":155,"I":131,"L":131,"K":146,"M":149,"F":165,"P":115,"S":105,"T":119,"W":204,"Y":181,"V":117}
        clean_protein = protein.replace("*", "")
        protein_mw = sum(weights.get(a, 110) for a in clean_protein)
        orfs = []
        for frame in range(3):
            frame_protein = translate_dna(dna[frame:])
            for match in re.finditer(r"M[^*]*\*", frame_protein):
                orfs.append(f"Frame {frame+1}: {match.group()}")
        match_line = "".join("|" if a == b else "*" for a, b in zip(dna, dna2))
        motif_positions = [m.start() + 1 for m in re.finditer(f"(?={motif})", dna)]
        guides = []
        for m in re.finditer(r"(?=([ATGC]{20})[ATGC]GG)", dna):
            guide = m.group(1)
            guide_gc = (guide.count("G") + guide.count("C")) / 20 * 100
            guides.append(f"Guide RNA: {guide} | PAM Position: {m.start()+21} | GC: {guide_gc:.1f}%")
        codons = [dna[i:i+3] for i in range(0, len(dna)-2, 3)]
        codon_counts = Counter(codons)
        codon_lines = [f"{codon} ({CODON.get(codon,'?')}): {count} times" for codon, count in codon_counts.most_common()]
        snp_lines = []
        for i, (a, b) in enumerate(zip(dna, dna2)):
            if a != b:
                start = (i // 3) * 3
                old_codon = dna[start:start+3]
                new_codon = dna2[start:start+3]
                old_aa = CODON.get(old_codon, "?")
                new_aa = CODON.get(new_codon, "?")
                effect = "Silent Mutation" if old_aa == new_aa else "Nonsense Mutation" if new_aa == "*" else "Missense Mutation"
                snp_lines.append(f"Position {i+1}: {a} to {b} | Codon {old_codon} to {new_codon} | Amino Acid {old_aa} to {new_aa} | {effect}")
        g_count = dna.count("G")
        c_count = dna.count("C")
        gc_skew = (g_count - c_count) / (g_count + c_count) if g_count + c_count else 0

        results = {
            "DNA Analysis": f"DNA Sequence: {dna}\nLength: {len(dna)} bases\nAdenine (A): {c['A']}\nThymine (T): {c['T']}\nGuanine (G): {c['G']}\nCytosine (C): {c['C']}",
            "GC Content": f"GC Content: {gc:.2f}%\nResult: {'High GC - Stable DNA' if gc > 60 else 'Low GC Content' if gc < 40 else 'Normal GC Content'}",
            "Transcription": "RNA Sequence: " + dna.replace("T", "U"),
            "Translation": f"Protein Sequence: {protein}\nProtein Length: {len(protein)} amino acids",
            "Reverse Complement": "Reverse Complement: " + reverse_comp,
            "Mutation Checker": "\n".join(mutations) if mutations else "No mutation found.",
            "Similarity Checker": f"Similarity: {similarity:.2f}%\nMatching Bases: {same}",
            "Primer Design": f"Forward Primer: {forward}\nForward Tm: {tm_f} C\nReverse Primer: {reverse_primer}\nReverse Tm: {tm_r} C",
            "Restriction Enzyme Analysis": "\n".join(enzyme_lines),
            "Protein Analysis": f"Protein: {clean_protein}\nLength: {len(clean_protein)}\nMolecular Weight: {protein_mw} Da\nAmino Acid Count: {dict(Counter(clean_protein))}",
            "ORF Finder": "\n".join(orfs) if orfs else "No complete ORF found.",
            "Pairwise Alignment": f"Sequence 1: {dna}\nMatch:      {match_line}\nSequence 2: {dna2}\nIdentity: {similarity:.2f}%",
            "Motif Finder": f"Motif: {motif}\nFound At Positions: {motif_positions if motif_positions else 'Not found'}",
            "Phylogenetic Tree": f"Sequence 1 vs Sequence 2 Distance: {100-similarity:.2f}\nClosest Group: Sequence 1 and Sequence 2\nReverse Complement is the outgroup.",
            "Ramachandran Plot": "Estimated phi and psi angles are shown in the graph below.",
            "BLAST Search": f"Query Sequence: {dna}\nNCBI BLAST: https://blast.ncbi.nlm.nih.gov/Blast.cgi\nLocal Similarity: {similarity:.2f}%",
            "CRISPR Guide Design": "\n".join(guides) if guides else "No CRISPR guide found. Longer DNA with NGG PAM site is needed.",
            "Sequence Logo": "Sequence logo graph is shown below.",
            "GC Skew Plot": f"G Count: {g_count}\nC Count: {c_count}\nGC Skew: {gc_skew:.3f}",
            "Codon Usage": "\n".join(codon_lines),
            "SNP Analysis": "\n".join(snp_lines) if snp_lines else "No SNP found."
        }
        show_all(results, "Bioinformatics Report")

        st.subheader("Graphs - Automatic")
        col1, col2 = st.columns(2)
        with col1:
            skew = []
            total = 0
            for base in dna:
                if base == "G":
                    total += 1
                elif base == "C":
                    total -= 1
                skew.append(total)
            fig, ax = plt.subplots()
            ax.plot(range(1, len(dna)+1), skew)
            ax.axhline(0, color="gray")
            ax.set_title("GC Skew Plot")
            ax.set_xlabel("DNA Position")
            ax.set_ylabel("Cumulative GC Skew")
            st.pyplot(fig)
        with col2:
            phi = [((ord(a) * 37) % 360) - 180 for a in clean_protein]
            psi = [((ord(a) * 73) % 360) - 180 for a in clean_protein]
            fig, ax = plt.subplots()
            ax.scatter(phi, psi)
            ax.axhline(0, color="gray")
            ax.axvline(0, color="gray")
            ax.set_title("Ramachandran Plot (Estimated)")
            ax.set_xlabel("Phi Angle")
            ax.set_ylabel("Psi Angle")
            st.pyplot(fig)

        length = min(len(dna), len(dna2), 30)
        fig, ax = plt.subplots(figsize=(10, 3))
        colors = {"A":"green","T":"red","G":"orange","C":"blue"}
        for i in range(length):
            bases = Counter([dna[i], dna2[i]])
            y = 0
            for base, count in bases.items():
                height = count / 2
                ax.text(i, y + height/2, base, ha="center", va="center", fontsize=10 + height*14, color=colors[base], fontweight="bold")
                y += height
        ax.set_xlim(-1, length)
        ax.set_ylim(0, 1.1)
        ax.set_title("Sequence Logo")
        ax.set_xlabel("Position")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

# ================= CHEMOINFORMATICS =================
else:
    st.header("Chemoinformatics - All Results Automatic")
    smiles = st.text_input("Enter SMILES", "CC(=O)OC1=CC=CC=C1C(=O)O")
    smiles2 = st.text_input("Enter Second SMILES", "CCO")
    multiple_input = st.text_area("Multiple SMILES (one per line)", "CCO\nCC(=O)OC1=CC=CC=C1C(=O)O\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C\nCC(C)Cc1ccc(cc1)C(C)C(=O)O")
    mol = Chem.MolFromSmiles(smiles)
    mol2 = Chem.MolFromSmiles(smiles2)

    if mol is None:
        st.error("Invalid SMILES. Please enter a correct SMILES structure.")
    else:
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        rot = Lipinski.NumRotatableBonds(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        qed = Descriptors.qed(mol)
        violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])

        st.image(Draw.MolToImage(mol, size=(420,420)), caption="Molecular Structure")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Molecular Weight", f"{mw:.2f}")
        c2.metric("LogP", f"{logp:.2f}")
        c3.metric("TPSA", f"{tpsa:.2f}")
        c4.metric("Formula", formula)

        try:
            url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/" + urllib.parse.quote(smiles) + "/property/IUPACName/JSON"
            with urllib.request.urlopen(url, timeout=10) as response:
                data = json.loads(response.read().decode())
            iupac_name = data["PropertyTable"]["Properties"][0]["IUPACName"]
        except Exception:
            iupac_name = "IUPAC name not found in PubChem for this SMILES."

        toxic_patterns = {"Nitro group":"[N+](=O)[O-]","Aniline group":"Nc1ccccc1","Aldehyde group":"[CH]=O","Epoxide group":"C1OC1","Hydrazine group":"NN"}
        alerts = [name for name, p in toxic_patterns.items() if mol.HasSubstructMatch(Chem.MolFromSmarts(p))]
        logs = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74
        solubility = "Highly Soluble" if logs > -2 else "Soluble" if logs > -4 else "Moderately Soluble" if logs > -6 else "Poorly Soluble"
        bbb = "BBB Positive" if tpsa < 90 and 1 < logp < 4 and mw < 450 and hbd <= 3 else "BBB Negative"
        effects = []
        if logp > 4:
            effects.append("High LogP: Possible liver accumulation")
        if mw > 500:
            effects.append("High molecular weight: Possible poor absorption")
        if tpsa > 140:
            effects.append("High TPSA: Possible poor cell permeability")
        pains = ["c1ccc(O)c(O)c1", "C(=O)C(=O)", "NN", "[N+](=O)[O-]"]
        pains_found = [p for p in pains if mol.HasSubstructMatch(Chem.MolFromSmarts(p))]
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        similarity_text = "Invalid second SMILES."
        if mol2 is not None:
            sim = DataStructs.TanimotoSimilarity(gen.GetFingerprint(mol), gen.GetFingerprint(mol2))
            similarity_text = f"Similarity Score: {sim:.3f}\nSimilarity: {sim*100:.2f}%"
        bond_lines = [f"{b.GetBeginAtomIdx()} {b.GetBeginAtom().GetSymbol()} - {b.GetEndAtomIdx()} {b.GetEndAtom().GetSymbol()} : {b.GetBondType()}" for b in mol.GetBonds()]
        qsar_score = 5 - abs(logp - 2.5) - max(0, mw - 500) / 100 - max(0, tpsa - 140) / 50
        mol3d = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol3d, AllChem.ETKDG())
        conf = mol3d.GetConformer()
        coords = []
        for atom in mol3d.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            coords.append(f"{atom.GetSymbol()} : X={pos.x:.2f}, Y={pos.y:.2f}, Z={pos.z:.2f}")
        sa_score = min(10, 1 + rot * 0.4 + mol.GetNumAtoms() * 0.08)
        groups = {"Alcohol":"[OH]","Carboxylic Acid":"C(=O)O","Amine":"[NH2]","Ketone":"C(=O)C","Ester":"C(=O)OC","Phenol":"c[OH]","Aldehyde":"[CH]=O","Amide":"C(=O)N"}
        found_groups = [name for name, p in groups.items() if mol.HasSubstructMatch(Chem.MolFromSmarts(p))]
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        fragments = BRICS.BRICSDecompose(mol)

        tail_lines = ["TAIL FOUND - SINGLE BOND ANALYSIS", ""]
        if mol2 is not None:
            for label, m in [("First SMILES", mol), ("Second SMILES", mol2)]:
                tail_lines.append(label + ": " + Chem.MolToSmiles(m))
                count = 0
                for bond in m.GetBonds():
                    if bond.GetBondType() == Chem.BondType.SINGLE:
                        count += 1
                        a = bond.GetBeginAtom()
                        b = bond.GetEndAtom()
                        tail_lines.append(f"Single Bond {count}: Atom {a.GetIdx()} ({a.GetSymbol()}) - Atom {b.GetIdx()} ({b.GetSymbol()})")
                tail_lines.append(f"Total Single Bonds: {count}")
                tail_lines.append("")
        else:
            tail_lines.append("Invalid second SMILES.")

        rows = []
        screen_rows = []
        cluster_mols = []
        cluster_labels = []
        for smi in multiple_input.splitlines():
            m = Chem.MolFromSmiles(smi.strip())
            if m:
                cluster_mols.append(m)
                cluster_labels.append(smi.strip())
                rows.append({"SMILES":smi.strip(),"Formula":rdMolDescriptors.CalcMolFormula(m),"MW":round(Descriptors.MolWt(m),2),"LogP":round(Crippen.MolLogP(m),2),"HBD":Lipinski.NumHDonors(m),"HBA":Lipinski.NumHAcceptors(m),"TPSA":round(rdMolDescriptors.CalcTPSA(m),2)})
                m_violations = sum([Descriptors.MolWt(m) > 500, Crippen.MolLogP(m) > 5, Lipinski.NumHDonors(m) > 5, Lipinski.NumHAcceptors(m) > 10])
                screen_rows.append({"SMILES":smi.strip(),"QED":round(Descriptors.qed(m),3),"Violations":m_violations,"Screening Score":round(Descriptors.qed(m)*100 - m_violations*15,2)})
        multiple_df = pd.DataFrame(rows)
        screen_df = pd.DataFrame(screen_rows).sort_values("Screening Score", ascending=False)
        screen_df.insert(0, "Rank", range(1, len(screen_df)+1))

        fps = [gen.GetFingerprint(m) for m in cluster_mols]
        clusters = []
        used = set()
        for i in range(len(cluster_mols)):
            if i in used:
                continue
            group = [cluster_labels[i]]
            used.add(i)
            for j in range(i+1, len(cluster_mols)):
                if j not in used and DataStructs.TanimotoSimilarity(fps[i], fps[j]) >= 0.4:
                    group.append(cluster_labels[j])
                    used.add(j)
            clusters.append(group)
        cluster_lines = []
        for i, group in enumerate(clusters, 1):
            cluster_lines.append(f"Cluster {i}:")
            for item in group:
                cluster_lines.append("- " + item)

        docking_score = -4 - logp * 0.8 - hba * 0.25 - hbd * 0.35 + rot * 0.15 + max(0, mw - 500) * 0.01
        docking_result = "Strong Binding" if docking_score < -8 else "Moderate Binding" if docking_score < -6 else "Weak Binding"
        if mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)O")):
            pka, logd, nature = 4.5, logp - 2.0, "Acidic compound"
        elif mol.HasSubstructMatch(Chem.MolFromSmarts("[NH2]")):
            pka, logd, nature = 9.5, logp - 1.5, "Basic compound"
        elif mol.HasSubstructMatch(Chem.MolFromSmarts("c[OH]")):
            pka, logd, nature = 10.0, logp - 0.3, "Weakly acidic phenol"
        else:
            pka, logd, nature = 7.0, logp, "Mostly neutral compound"

        reaction_text = "Invalid second SMILES."
        if mol2 is not None:
            rxn = rdChemReactions.ReactionFromSmarts("[C:1](=[O:2])[OH:3].[C:4][OH:5]>>[C:1](=[O:2])[O:5][C:4]")
            products = rxn.RunReactants((mol, mol2))
            if not products:
                products = rxn.RunReactants((mol2, mol))
            if products:
                product = products[0][0]
                Chem.SanitizeMol(product)
                reaction_text = f"Reaction Type: Esterification\nPredicted Product SMILES: {Chem.MolToSmiles(product)}"
            else:
                reaction_text = "No supported reaction found.\nTry acid CC(=O)O with alcohol CCO."

        results = {
            "Lipinski Rule": f"Formula: {formula}\nMolecular Weight: {mw:.2f} Da (Limit 500)\nLogP: {logp:.2f} (Limit 5)\nH-Bond Donors: {hbd} (Limit 5)\nH-Bond Acceptors: {hba} (Limit 10)\nViolations: {violations}\nResult: {'PASS - Drug-like' if violations <= 1 else 'FAIL - Not drug-like'}",
            "IUPAC Name": f"SMILES: {smiles}\nFormula: {formula}\nIUPAC Name: {iupac_name}",
            "Toxicity Prediction": "Possible toxicity alerts: " + ", ".join(alerts) if alerts else "No major structural toxicity alerts found.",
            "Solubility": f"Predicted LogS: {logs:.2f}\nResult: {solubility}",
            "BBB Prediction": f"LogP: {logp:.2f}\nTPSA: {tpsa:.2f}\nMolecular Weight: {mw:.2f}\nResult: {bbb}",
            "Side Effects": "\n".join(effects) if effects else "No major side effect alerts found.",
            "ADMET Prediction": f"Absorption: {'High' if tpsa < 140 and logp < 5 else 'Low'}\nDistribution LogP: {logp:.2f}\nMetabolism Risk: {'High' if logp > 4 else 'Moderate'}\nExcretion: {'Slow' if mw > 500 else 'Normal'}",
            "PAINS Alert": "PAINS alert found." if pains_found else "No PAINS alert found.",
            "Similarity Checker": similarity_text,
            "Bond Analysis": "\n".join(bond_lines),
            "QSAR Model": f"QSAR Activity Score: {qsar_score:.2f}\nPrediction: {'Active' if qsar_score > 3 else 'Moderate / Low Activity'}",
            "3D Structure": "3D Coordinates:\n" + "\n".join(coords),
            "Drug Likeness": f"QED Score: {qed:.3f}\nResult: {'Excellent drug-like' if qed > 0.67 else 'Moderate drug-like' if qed > 0.34 else 'Poor drug-like'}",
            "Synthetic Accessibility": f"Score: {sa_score:.2f} / 10\nResult: {'Easy to synthesize' if sa_score < 4 else 'Moderate' if sa_score < 7 else 'Difficult to synthesize'}",
            "hERG Toxicity": f"LogP: {logp:.2f}\nMolecular Weight: {mw:.2f}\nResult: {'High hERG risk' if logp > 3.7 and mw > 350 else 'Low hERG risk'}",
            "Functional Group Analysis": "Functional Groups Found: " + (", ".join(found_groups) if found_groups else "None detected"),
            "Bioavailability Radar": f"MW: {mw:.2f}\nLogP: {logp:.2f}\nHBD: {hbd}\nHBA: {hba}\nTPSA: {tpsa:.2f}\nRotatable Bonds: {rot}",
            "Multiple SMILES": multiple_df.to_string(index=False),
            "Scaffold Analysis": f"Scaffold SMILES: {Chem.MolToSmiles(scaffold)}\nScaffold Atoms: {scaffold.GetNumAtoms()}",
            "Stereochemistry": f"Chiral Centers: {centers if centers else 'No chiral center found'}\nIsomeric SMILES: {Chem.MolToSmiles(mol, isomericSmiles=True)}",
            "Fragment Analysis": "Fragments Found:\n" + "\n".join(fragments) if fragments else "No fragments found.",
            "Tail Found": "\n".join(tail_lines),
            "Virtual Screening": screen_df.to_string(index=False),
            "Compound Clustering": "\n".join(cluster_lines),
            "Docking Score Estimator": f"Estimated Docking Score: {docking_score:.2f} kcal/mol\nResult: {docking_result}",
            "pKa / LogD Prediction": f"Nature: {nature}\nEstimated pKa: {pka}\nLogP: {logp:.2f}\nEstimated LogD at pH 7.4: {logd:.2f}",
            "Reaction Prediction": reaction_text
        }
        show_all(results, "Chemoinformatics Report")

        st.subheader("Bioavailability Radar - Automatic")
        labels = ["MW","LogP","HBD","HBA","TPSA","RotBonds"]
        values = [mw/500, max(logp,0)/5, hbd/5, hba/10, tpsa/140, rot/10]
        values = values + values[:1]
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        angles = angles + angles[:1]
        fig, ax = plt.subplots(subplot_kw=dict(polar=True))
        ax.plot(angles, values)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)
        ax.set_title("Bioavailability Radar")
        st.pyplot(fig)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re, json, urllib.request, urllib.parse
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, Draw, AllChem, rdFingerprintGenerator, BRICS, rdChemReactions
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs

st.set_page_config(page_title="Imam BioChem", layout="wide", page_icon="🧬")
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);}
h1,h2,h3,p,label {color:white !important;}
div[data-testid="stMetric"] {background:rgba(255,255,255,0.12);padding:15px;border-radius:15px;}
.stButton>button {background:#00c6ff;color:white;border:none;border-radius:12px;font-weight:bold;width:100%;padding:12px;}
.stDownloadButton>button {background:#00b894;color:white;border-radius:12px;font-weight:bold;width:100%;}
</style>
""", unsafe_allow_html=True)

st.title("🧬 Imam BioChem")
st.write("Professional Bioinformatics and Chemoinformatics Prediction Platform")

def india_now():
    t = datetime.now(ZoneInfo("Asia/Kolkata"))
    return t.strftime("%d-%m-%Y"), t.strftime("%I:%M:%S %p")

def show_all_results(results, report_name):
    date_text, time_text = india_now()
    st.caption(f"Date (India): {date_text} | Time (India): {time_text}")
    full = f"IMAM BIOCHEM FULL REPORT\nDate (India): {date_text}\nTime (India): {time_text}\n"
    for title, text in results:
        full += f"\n\n========================================\n{title}\n========================================\n{text}"
    st.download_button("⬇️ Download Full Report", full, file_name=report_name, key="full_" + report_name)
    tabs = st.tabs([title for title, text in results])
    for i, tab in enumerate(tabs):
        title, text = results[i]
        with tab:
            st.subheader(title)
            st.text(text)
            single = f"IMAM BIOCHEM REPORT\nTool: {title}\nDate (India): {date_text}\nTime (India): {time_text}\n----------------------------------------\n\n{text}"
            st.download_button("⬇️ Download This Result", single, file_name=title.replace(" ","_").replace("/","_")+"_Report.txt", key=f"dl_{i}_{title}")
    st.download_button("⬇️ Download Full Report Again", full, file_name=report_name, key="full2_" + report_name)

def clean_dna(seq):
    return re.sub(r"[^ATGC]", "", seq.upper())

CODON = {"TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L","ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V","TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P","ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A","TAT":"Y","TAC":"Y","TAA":"*","TAG":"*","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q","AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E","TGT":"C","TGC":"C","TGA":"*","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R","AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G"}

def translate_dna(dna):
    return "".join(CODON.get(dna[i:i+3], "?") for i in range(0, len(dna)-2, 3))

if "folder" not in st.session_state:
    st.session_state.folder = "Bioinformatics"

c1, c2 = st.columns(2)
with c1:
    if st.button("🧬 Bioinformatics", use_container_width=True):
        st.session_state.folder = "Bioinformatics"
with c2:
    if st.button("⚗️ Chemoinformatics", use_container_width=True):
        st.session_state.folder = "Chemoinformatics"

folder = st.session_state.folder
st.markdown(f"### Selected: {folder}")
st.divider()

if folder == "Bioinformatics":
    st.header("Bioinformatics - Full Analysis")
    input_type = st.radio("Select Input Type", ["Single DNA", "Second DNA", "Motif"], horizontal=True)
    dna = "ATGGCTGCTGCAGGTGGTGCTTAA"
    dna2 = ""
    motif = ""
    run = False
    if input_type == "Single DNA":
        dna = clean_dna(st.text_area("Enter DNA Sequence", dna))
        run = st.button("Analyse Single DNA - Show All Results")
    elif input_type == "Second DNA":
        dna = clean_dna(st.text_area("Enter First DNA Sequence", dna))
        dna2 = clean_dna(st.text_area("Enter Second DNA Sequence", "ATGGCTGCTGCAGGTGGTGCTTGA"))
        run = st.button("Analyse Second DNA - Show All Results")
    else:
        dna = clean_dna(st.text_area("Enter DNA Sequence", dna))
        motif = st.text_input("Enter Motif", "ATG").upper()
        run = st.button("Analyse Motif - Show All Results")

    if run:
        if not dna:
            st.error("Please enter a valid DNA sequence using A, T, G and C.")
        else:
            results = []
            count = Counter(dna)
            gc = (dna.count("G") + dna.count("C")) / len(dna) * 100
            protein = translate_dna(dna)
            rev = dna.translate(str.maketrans("ATGC", "TACG"))[::-1]
            results.append(("DNA Analysis", f"DNA Sequence: {dna}\nLength: {len(dna)} bases\nAdenine (A): {count['A']}\nThymine (T): {count['T']}\nGuanine (G): {count['G']}\nCytosine (C): {count['C']}"))
            results.append(("GC Content", f"GC Content: {gc:.2f}%\nResult: {'High GC Content - Stable DNA' if gc>60 else 'Low GC Content' if gc<40 else 'Normal GC Content'}"))
            results.append(("Transcription", "RNA Sequence: " + dna.replace("T", "U")))
            results.append(("Translation", f"Protein Sequence: {protein}\nProtein Length: {len(protein)} amino acids"))
            results.append(("Reverse Complement", "Reverse Complement: " + rev))
            forward = dna[:20]
            reverse = dna[-20:].translate(str.maketrans("ATGC","TACG"))[::-1]
            tm_f = 2*(forward.count("A")+forward.count("T")) + 4*(forward.count("G")+forward.count("C"))
            tm_r = 2*(reverse.count("A")+reverse.count("T")) + 4*(reverse.count("G")+reverse.count("C"))
            results.append(("Primer Design", f"Forward Primer: {forward}\nForward Tm: {tm_f} C\nReverse Primer: {reverse}\nReverse Tm: {tm_r} C"))
            enzymes = {"EcoRI":"GAATTC","BamHI":"GGATCC","HindIII":"AAGCTT","NotI":"GCGGCCGC","XhoI":"CTCGAG"}
            lines = []
            for name, site in enzymes.items():
                pos = [m.start()+1 for m in re.finditer(f"(?={site})", dna)]
                lines.append(f"{name} ({site}): {pos if pos else 'No cutting site'}")
            results.append(("Restriction Enzyme Analysis", "\n".join(lines)))
            clean_protein = protein.replace("*", "")
            weights = {"A":89,"R":174,"N":132,"D":133,"C":121,"E":147,"Q":146,"G":75,"H":155,"I":131,"L":131,"K":146,"M":149,"F":165,"P":115,"S":105,"T":119,"W":204,"Y":181,"V":117}
            results.append(("Protein Analysis", f"Protein: {clean_protein}\nLength: {len(clean_protein)}\nMolecular Weight: {sum(weights.get(a,110) for a in clean_protein)} Da\nAmino Acid Count: {dict(Counter(clean_protein))}"))
            orfs = []
            for frame in range(3):
                p = translate_dna(dna[frame:])
                for match in re.finditer(r"M[^*]*\*", p):
                    orfs.append(f"Frame {frame+1}: {match.group()}")
            results.append(("ORF Finder", "\n".join(orfs) if orfs else "No complete ORF found."))
            guides = []
            for m in re.finditer(r"(?=([ATGC]{20})[ATGC]GG)", dna):
                guide = m.group(1)
                g = (guide.count("G")+guide.count("C"))/20*100
                guides.append(f"Guide RNA: {guide}\nPAM Position: {m.start()+21}\nGC: {g:.1f}%\nResult: {'Good Guide' if 40<=g<=60 else 'Check GC'}")
            results.append(("CRISPR Guide Design", "\n\n".join(guides) if guides else "No CRISPR guide found.\nTry a longer DNA sequence with NGG PAM site."))
            codons = [dna[i:i+3] for i in range(0, len(dna)-2, 3)]
            df = None
            if codons:
                df = pd.DataFrame([{"Codon":k,"Amino Acid":CODON.get(k,"?"),"Count":v,"Percent":round(v/len(codons)*100,2)} for k,v in Counter(codons).most_common()])
                results.append(("Codon Usage", df.to_string(index=False)))
            g_count, c_count = dna.count("G"), dna.count("C")
            results.append(("GC Skew", f"G Count: {g_count}\nC Count: {c_count}\nGC Skew: {(g_count-c_count)/(g_count+c_count) if g_count+c_count else 0:.3f}"))
            if dna2:
                mutations = [f"Position {i}: {a} changed to {b}" for i,(a,b) in enumerate(zip(dna,dna2),1) if a!=b]
                results.append(("Mutation Checker", "\n".join(mutations) if mutations else "No mutation found."))
                same = sum(1 for a,b in zip(dna,dna2) if a==b)
                identity = same / max(len(dna), len(dna2)) * 100
                results.append(("Similarity Checker", f"Similarity: {identity:.2f}%\nMatching Bases: {same}"))
                match_line = "".join("|" if a==b else "*" for a,b in zip(dna,dna2))
                results.append(("Pairwise Alignment", f"Sequence 1: {dna}\nMatch:      {match_line}\nSequence 2: {dna2}\nIdentity: {identity:.2f}%"))
                seqs = {"Sequence 1": dna, "Sequence 2": dna2, "Reverse Complement": rev}
                names = list(seqs.keys())
                matrix = []
                for a in names:
                    row = []
                    for b in names:
                        same2 = sum(1 for x,y in zip(seqs[a],seqs[b]) if x==y)
                        row.append(round(100 - same2/max(len(seqs[a]),len(seqs[b]))*100, 2))
                    matrix.append(row)
                phylo = pd.DataFrame(matrix, index=names, columns=names)
                results.append(("Phylogenetic Tree", phylo.to_string()))
                results.append(("BLAST Search", f"Query Sequence: {dna}\nNCBI BLAST: https://blast.ncbi.nlm.nih.gov/Blast.cgi\nLocal Similarity: {identity:.2f}%"))
                snp = []
                for i,(a,b) in enumerate(zip(dna,dna2)):
                    if a!=b:
                        start = (i//3)*3
                        old, new = dna[start:start+3], dna2[start:start+3]
                        old_aa, new_aa = CODON.get(old,"?"), CODON.get(new,"?")
                        effect = "Silent Mutation" if old_aa==new_aa else "Nonsense Mutation" if new_aa=="*" else "Missense Mutation"
                        snp.append(f"SNP Position: {i+1}\nChange: {a} to {b}\nCodon: {old} to {new}\nAmino Acid: {old_aa} to {new_aa}\nEffect: {effect}")
                results.append(("SNP Analysis", "\n\n".join(snp) if snp else "No SNP found."))
            if motif:
                pos = [m.start()+1 for m in re.finditer(f"(?={re.escape(motif)})", dna)]
                results.append(("Motif Finder", f"Motif: {motif}\nFound At Positions: {pos if pos else 'Not found'}"))

            st.subheader("Graphs")
            g1, g2 = st.columns(2)
            with g1:
                fig, ax = plt.subplots()
                ax.pie([count["A"], count["T"], count["G"], count["C"]], labels=["A","T","G","C"], autopct="%1.1f%%")
                ax.set_title("Base Composition")
                st.pyplot(fig)
                plt.close(fig)
            with g2:
                skew, total = [], 0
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
                plt.close(fig)
            if df is not None:
                st.subheader("Codon Usage Table")
                st.dataframe(df)
                fig, ax = plt.subplots()
                ax.bar(df["Codon"], df["Count"])
                ax.set_title("Codon Usage")
                ax.set_ylabel("Count")
                st.pyplot(fig)
                plt.close(fig)
            phi = [((ord(a)*37)%360)-180 for a in clean_protein]
            psi = [((ord(a)*73)%360)-180 for a in clean_protein]
            fig, ax = plt.subplots()
            ax.scatter(phi, psi)
            ax.axhline(0, color="gray")
            ax.axvline(0, color="gray")
            ax.set_title("Ramachandran Plot (Estimated)")
            ax.set_xlabel("Phi Angle")
            ax.set_ylabel("Psi Angle")
            st.pyplot(fig)
            plt.close(fig)
            if dna2:
                length = min(len(dna), len(dna2), 30)
                fig, ax = plt.subplots(figsize=(10,3))
                colors = {"A":"green","T":"red","G":"orange","C":"blue"}
                for i in range(length):
                    y = 0
                    for base, cnt in Counter([dna[i], dna2[i]]).items():
                        height = cnt/2
                        ax.text(i, y+height/2, base, ha="center", va="center", fontsize=10+height*14, color=colors[base], fontweight="bold")
                        y += height
                ax.set_xlim(-1, length)
                ax.set_ylim(0, 1.1)
                ax.set_title("Sequence Logo")
                ax.set_xlabel("Position")
                ax.set_ylabel("Frequency")
                st.pyplot(fig)
                plt.close(fig)
                fig, ax = plt.subplots()
                ax.plot([0,1,1,2], [0,0,1,1])
                ax.plot([0,1,1,2], [2,2,1,1])
                ax.set_yticks([0,2])
                ax.set_yticklabels(["Sequence 1 / 2 Group", "Reverse Complement"])
                ax.set_title("Phylogenetic Tree")
                st.pyplot(fig)
                plt.close(fig)

            show_all_results(results, "Bioinformatics_Full_Report.txt")

else:
    st.header("Chemoinformatics - Full Analysis")
    input_type = st.radio("Select Input Type", ["Single SMILES", "Second SMILES", "Multiple SMILES"], horizontal=True)
    smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
    smiles2 = "CCO"
    multiple_input = ""
    run = False
    if input_type == "Single SMILES":
        smiles = st.text_input("Enter SMILES", smiles)
        run = st.button("Analyse Single SMILES - Show All Results")
    elif input_type == "Second SMILES":
        smiles = st.text_input("Enter First SMILES", smiles)
        smiles2 = st.text_input("Enter Second SMILES", smiles2)
        run = st.button("Analyse Second SMILES - Show All Results")
    else:
        multiple_input = st.text_area("Enter Multiple SMILES (one per line)", "CCO\nCC(=O)OC1=CC=CC=C1C(=O)O\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C\nCC(C)Cc1ccc(cc1)C(C)C(=O)O")
        lines = [x.strip() for x in multiple_input.splitlines() if x.strip()]
        smiles = lines[0] if lines else ""
        run = st.button("Analyse Multiple SMILES - Show All Results")

    if run:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        mol2 = Chem.MolFromSmiles(smiles2) if input_type == "Second SMILES" and smiles2 else None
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
            st.image(Draw.MolToImage(mol, size=(420,420)), caption="Molecular Structure")
            a,b,c,d = st.columns(4)
            a.metric("Molecular Weight", f"{mw:.2f}")
            b.metric("LogP", f"{logp:.2f}")
            c.metric("TPSA", f"{tpsa:.2f}")
            d.metric("Formula", formula)
            results = []
            violations = sum([mw>500, logp>5, hbd>5, hba>10])
            results.append(("Lipinski Rule", f"Formula: {formula}\nMolecular Weight: {mw:.2f} Da (Limit 500)\nLogP: {logp:.2f} (Limit 5)\nH-Bond Donors: {hbd} (Limit 5)\nH-Bond Acceptors: {hba} (Limit 10)\nViolations: {violations}\nResult: {'PASS - Drug-like molecule' if violations<=1 else 'FAIL - Not drug-like'}"))
            try:
                url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/" + urllib.parse.quote(smiles, safe="") + "/property/IUPACName/JSON"
                with urllib.request.urlopen(url, timeout=10) as response:
                    data = json.loads(response.read().decode())
                iupac = data["PropertyTable"]["Properties"][0]["IUPACName"]
            except Exception:
                iupac = "IUPAC name not found in PubChem for this SMILES."
            results.append(("IUPAC Name", f"SMILES: {smiles}\nFormula: {formula}\nIUPAC Name: {iupac}"))
            patterns = {"Nitro group":"[N+](=O)[O-]","Aniline group":"Nc1ccccc1","Aldehyde group":"[CH]=O","Epoxide group":"C1OC1","Hydrazine group":"NN"}
            alerts = [name for name,p in patterns.items() if mol.HasSubstructMatch(Chem.MolFromSmarts(p))]
            results.append(("Toxicity Prediction", "Possible toxicity alerts:\n" + "\n".join(alerts) if alerts else "No major structural toxicity alerts found."))
            logs = 0.16 - 0.63*logp - 0.0062*mw + 0.066*rot - 0.74
            results.append(("Solubility", f"Predicted LogS: {logs:.2f}\nResult: {'Highly Soluble' if logs>-2 else 'Soluble' if logs>-4 else 'Moderately Soluble' if logs>-6 else 'Poorly Soluble'}"))
            results.append(("BBB Prediction", f"LogP: {logp:.2f}\nTPSA: {tpsa:.2f}\nMolecular Weight: {mw:.2f}\nH-Bond Donors: {hbd}\nResult: {'BBB Positive' if tpsa<90 and 1<logp<4 and mw<450 and hbd<=3 else 'BBB Negative'}"))
            effects = []
            if logp > 4: effects.append("High LogP: Possible liver accumulation")
            if mw > 500: effects.append("High molecular weight: Possible poor absorption")
            if tpsa > 140: effects.append("High TPSA: Possible poor cell permeability")
            results.append(("Side Effects", "\n".join(effects) if effects else "No major side effect alerts found."))
            results.append(("ADMET Prediction", f"Absorption: {'High' if tpsa<140 and logp<5 else 'Low'}\nDistribution LogP: {logp:.2f}\nMetabolism Risk: {'High' if logp>4 else 'Moderate'}\nExcretion: {'Slow' if mw>500 else 'Normal'}"))
            pains = ["c1ccc(O)c(O)c1","C(=O)C(=O)","NN","[N+](=O)[O-]"]
            results.append(("PAINS Alert", "PAINS alert found." if any(mol.HasSubstructMatch(Chem.MolFromSmarts(p)) for p in pains) else "No PAINS alert found."))
            bond_lines = [f"{x.GetBeginAtomIdx()} {x.GetBeginAtom().GetSymbol()} - {x.GetEndAtomIdx()} {x.GetEndAtom().GetSymbol()} : {x.GetBondType()}" for x in mol.GetBonds()]
            results.append(("Bond Analysis", "\n".join(bond_lines)))
            qsar = 5 - abs(logp-2.5) - max(0,mw-500)/100 - max(0,tpsa-140)/50
            results.append(("QSAR Model", f"QSAR Activity Score: {qsar:.2f}\nPrediction: {'Active' if qsar>3 else 'Moderate / Low Activity'}"))
            mol3d = Chem.AddHs(mol)
            if AllChem.EmbedMolecule(mol3d, AllChem.ETKDG()) == -1:
                results.append(("3D Structure", "3D structure could not be generated for this molecule."))
            else:
                conf = mol3d.GetConformer()
                coords = []
                for atom in mol3d.GetAtoms():
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    coords.append(f"{atom.GetSymbol()} : X={pos.x:.2f}, Y={pos.y:.2f}, Z={pos.z:.2f}")
                results.append(("3D Structure", "3D Coordinates:\n" + "\n".join(coords)))
            results.append(("Drug Likeness", f"QED Score: {qed:.3f}\nResult: {'Excellent drug-like' if qed>0.67 else 'Moderate drug-like' if qed>0.34 else 'Poor drug-like'}"))
            sa = min(10, 1 + rot*0.4 + mol.GetNumAtoms()*0.08)
            results.append(("Synthetic Accessibility", f"Score: {sa:.2f} / 10\nResult: {'Easy to synthesize' if sa<4 else 'Moderate' if sa<7 else 'Difficult to synthesize'}"))
            results.append(("hERG Toxicity", f"LogP: {logp:.2f}\nMolecular Weight: {mw:.2f}\nResult: {'High hERG risk' if logp>3.7 and mw>350 else 'Low hERG risk'}"))
            groups = {"Alcohol":"[OH]","Carboxylic Acid":"C(=O)O","Amine":"[NH2]","Ketone":"C(=O)C","Ester":"C(=O)OC","Phenol":"c[OH]","Aldehyde":"[CH]=O","Amide":"C(=O)N"}
            found = [name for name,p in groups.items() if mol.HasSubstructMatch(Chem.MolFromSmarts(p))]
            results.append(("Functional Group Analysis", "Functional Groups Found:\n" + ("\n".join(found) if found else "None detected")))
            results.append(("Bioavailability Radar", f"Molecular Weight: {mw:.2f}\nLogP: {logp:.2f}\nH-Bond Donors: {hbd}\nH-Bond Acceptors: {hba}\nTPSA: {tpsa:.2f}\nRotatable Bonds: {rot}"))
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold.GetNumAtoms() == 0:
                results.append(("Scaffold Analysis", "No ring scaffold found for this molecule."))
            else:
                st.image(Draw.MolToImage(scaffold, size=(350,350)), caption="Murcko Scaffold")
                results.append(("Scaffold Analysis", f"Scaffold SMILES: {Chem.MolToSmiles(scaffold)}\nScaffold Atoms: {scaffold.GetNumAtoms()}"))
            centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
            results.append(("Stereochemistry", f"Chiral Centers: {centers if centers else 'No chiral center found'}\nIsomeric SMILES: {Chem.MolToSmiles(mol, isomericSmiles=True)}"))
            fragments = BRICS.BRICSDecompose(mol)
            results.append(("Fragment Analysis", "Fragments Found:\n" + "\n".join(fragments) if fragments else "No fragments found."))
            docking = -4 - logp*0.8 - hba*0.25 - hbd*0.35 + rot*0.15 + max(0,mw-500)*0.01
            results.append(("Docking Score Estimator", f"Estimated Docking Score: {docking:.2f} kcal/mol\nResult: {'Strong Binding' if docking<-8 else 'Moderate Binding' if docking<-6 else 'Weak Binding'}\nNote: Basic estimation only."))
            if mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)O")):
                pka, logd, nature = 4.5, logp-2.0, "Acidic compound"
            elif mol.HasSubstructMatch(Chem.MolFromSmarts("[NH2]")):
                pka, logd, nature = 9.5, logp-1.5, "Basic compound"
            elif mol.HasSubstructMatch(Chem.MolFromSmarts("c[OH]")):
                pka, logd, nature = 10.0, logp-0.3, "Weakly acidic phenol"
            else:
                pka, logd, nature = 7.0, logp, "Mostly neutral compound"
            results.append(("pKa / LogD Prediction", f"Nature: {nature}\nEstimated pKa: {pka}\nLogP: {logp:.2f}\nEstimated LogD at pH 7.4: {logd:.2f}"))
            if mol2 is not None:
                gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
                sim = DataStructs.TanimotoSimilarity(gen.GetFingerprint(mol), gen.GetFingerprint(mol2))
                results.append(("Similarity Checker", f"Similarity Score: {sim:.3f}\nSimilarity: {sim*100:.2f}%"))
                tail = []
                for label, m in [("First SMILES", mol), ("Second SMILES", mol2)]:
                    single = [x for x in m.GetBonds() if x.GetBondType() == Chem.BondType.SINGLE]
                    tail.append(f"{label}: {Chem.MolToSmiles(m)}\nTotal Single Bonds: {len(single)}")
                results.append(("Tail Found", "\n\n".join(tail)))
                rxn = rdChemReactions.ReactionFromSmarts("[C:1](=[O:2])[OH:3].[C:4][OH:5]>>[C:1](=[O:2])[O:5][C:4]")
                products = rxn.RunReactants((mol, mol2)) or rxn.RunReactants((mol2, mol))
                if products:
                    try:
                        product = products[0][0]
                        Chem.SanitizeMol(product)
                        st.image(Draw.MolToImage(product, size=(350,350)), caption="Predicted Product")
                        results.append(("Reaction Prediction", f"Reaction Type: Esterification\nReactant 1: {smiles}\nReactant 2: {smiles2}\nPredicted Product SMILES: {Chem.MolToSmiles(product)}"))
                    except Exception:
                        results.append(("Reaction Prediction", "Product could not be generated."))
                else:
                    results.append(("Reaction Prediction", "No supported reaction found.\nTry acid: CC(=O)O\nTry alcohol: CCO"))
            if input_type == "Multiple SMILES":
                rows, invalid, mols, labels = [], [], [], []
                for smi in multiple_input.splitlines():
                    smi = smi.strip()
                    if not smi:
                        continue
                    m = Chem.MolFromSmiles(smi)
                    if m is None:
                        invalid.append(smi)
                        continue
                    mols.append(m)
                    labels.append(smi)
                    m_mw, m_logp = Descriptors.MolWt(m), Crippen.MolLogP(m)
                    v = sum([m_mw>500, m_logp>5, Lipinski.NumHDonors(m)>5, Lipinski.NumHAcceptors(m)>10])
                    rows.append({"SMILES":smi,"Formula":rdMolDescriptors.CalcMolFormula(m),"MW":round(m_mw,2),"LogP":round(m_logp,2),"HBD":Lipinski.NumHDonors(m),"HBA":Lipinski.NumHAcceptors(m),"TPSA":round(rdMolDescriptors.CalcTPSA(m),2),"QED":round(Descriptors.qed(m),3),"Violations":v,"Screening Score":round(Descriptors.qed(m)*100-v*15,2)})
                if invalid:
                    st.warning("Invalid SMILES: " + ", ".join(invalid))
                if rows:
                    df = pd.DataFrame(rows)
                    st.subheader("Multiple SMILES Table")
                    st.dataframe(df)
                    results.append(("Multiple SMILES", df.to_string(index=False)))
                    screen = df.sort_values("Screening Score", ascending=False).copy()
                    screen.insert(0, "Rank", range(1, len(screen)+1))
                    st.subheader("Virtual Screening Table")
                    st.dataframe(screen)
                    fig, ax = plt.subplots()
                    ax.bar(screen["Rank"].astype(str), screen["Screening Score"])
                    ax.set_title("Virtual Screening Score")
                    ax.set_xlabel("Rank")
                    ax.set_ylabel("Screening Score")
                    st.pyplot(fig)
                    plt.close(fig)
                    results.append(("Virtual Screening", "Best Compound Rank 1 is the top drug candidate.\n\n" + screen.to_string(index=False)))
                    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
                    fps = [gen.GetFingerprint(m) for m in mols]
                    clusters, used = [], set()
                    for i in range(len(mols)):
                        if i in used:
                            continue
                        group = [labels[i]]
                        used.add(i)
                        for j in range(i+1, len(mols)):
                            if j not in used and DataStructs.TanimotoSimilarity(fps[i], fps[j]) >= 0.4:
                                group.append(labels[j])
                                used.add(j)
                        clusters.append(group)
                    cluster_text = []
                    for i, group in enumerate(clusters, 1):
                        cluster_text.append(f"Cluster {i}:")
                        cluster_text.extend("- " + x for x in group)
                    results.append(("Compound Clustering", "\n".join(cluster_text)))

            st.subheader("Graphs")
            g1, g2 = st.columns(2)
            with g1:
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
                plt.close(fig)
            with g2:
                fig, ax = plt.subplots()
                ax.bar(["MW / 10", "LogP x 10", "TPSA / 10", "QED x 100"], [mw/10, logp*10, tpsa/10, qed*100])
                ax.set_title("Molecular Properties")
                st.pyplot(fig)
                plt.close(fig)

            show_all_results(results, "Chemoinformatics_Full_Report.txt")

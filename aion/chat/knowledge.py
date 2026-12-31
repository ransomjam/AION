"""aion.chat.knowledge — First-party Sovereign Knowledge Base & Paraphrase Engine.

Provides a curated, 100% AION-owned knowledge base covering:
  - Project AION (identity, architecture, training pipeline, roadmap, capabilities)
  - Mobile Money & MoMo / Orange Money safety (EN & FR)
  - Cybersecurity & fraud defense fundamentals (EN & FR)
  - AI, Machine Learning, Transformers, SFT, DPO, and RAG
  - Core software engineering & general STEM foundations

Serves two unified purposes:
  1. **Training data generation** (``generate_paraphrase_sft``,
     ``generate_rag_sft``, ``generate_self_awareness_dpo``) so AION's weights
     generalize across natural human paraphrases AND learn grounded RAG reading.
  2. **Live offline retrieval** (``SovereignKnowledgeBase``) for zero-dependency
     BM25 grounding inside ``aion.chat.rag`` and public chat.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from aion.chat.template import DEFAULT_SYSTEM_PROMPT


def normalize_for_retrieval(text: str) -> str:
    """Fold accents, lowercase, and harmonize common compound terms (EN + FR)."""
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    # Harmonize common two-word / shorthand variants
    s = re.sub(r"\bcyber\s+security\b", "cybersecurity", s)
    s = re.sub(r"\bcyber\s+securite\b", "cybersecurite cybersecurity", s)
    s = re.sub(r"\bmomo\b", "momo mobile money mtn", s)
    s = re.sub(r"\bmobile\s+money\b", "mobile money momo", s)
    s = re.sub(r"\b2fa\b", "2fa two factor authentication", s)
    s = re.sub(r"\bmfa\b", "mfa multi factor authentication", s)
    s = re.sub(r"\botp\b", "otp one time password code", s)
    s = re.sub(r"\bsqli\b", "sqli sql injection", s)
    s = re.sub(r"\bllm\b", "llm large language model", s)
    s = re.sub(r"\brag\b", "rag retrieval augmented generation", s)
    return s


@dataclass(frozen=True)
class KnowledgeCard:
    id: str
    domain: str
    language: str                    # "en" | "fr"
    title: str
    fact: str                        # Compact grounded passage used for RAG
    answer: str                      # Clean direct assistant explanation
    questions: tuple[str, ...]       # Diverse natural human phrasings


# ── Curated First-Party Sovereign Knowledge Cards (EN + FR) ───────────────────

KNOWLEDGE_CARDS: tuple[KnowledgeCard, ...] = (
    # ── 1. Project AION, Identity & Capabilities ──────────────────────────────
    KnowledgeCard(
        id="aion-identity",
        domain="aion",
        language="en",
        title="Who AION Is",
        fact=(
            "AION is an independent, 100% sovereign AI assistant built from scratch inside Project AION. "
            "It uses its own byte-level BPE tokenizer, its own RoPE/RMSNorm/GQA/SwiGLU transformer engine, "
            "and first-party weights trained from random initialization with zero borrowed third-party base weights."
        ),
        answer=(
            "I am AION, an independent AI assistant trained 100% from scratch inside Project AION. "
            "Every layer—my byte-level BPE tokenizer, my RoPE/GQA/SwiGLU transformer engine, and my weights—"
            "was built and trained from random initialization without borrowing external base models."
        ),
        questions=(
            "Who are you?",
            "Hello! Who are you?",
            "What is your name?",
            "Tell me who you are.",
            "Who is AION?",
            "Introduce yourself.",
            "Who built you?",
            "Are you ChatGPT or Claude?",
            "Are you an independent AI?",
        ),
    ),
    KnowledgeCard(
        id="aion-project",
        domain="aion",
        language="en",
        title="What Project AION Is",
        fact=(
            "Project AION is an independent AI research and engineering platform building sovereign, "
            "offline-capable language models from scratch. It includes a Research OS for dataset curation, "
            "custom BPE tokenization, modern transformer pretraining, assistant-masked SFT, RPO-DPO alignment, "
            "offline BM25 RAG retrieval, and quantitative BPC/perplexity evaluation."
        ),
        answer=(
            "Project AION is an independent AI research platform focused on building 100% sovereign, "
            "privacy-first language models from scratch—without relying on third-party base weights. "
            "It spans the entire stack: custom byte-level BPE tokenizers, a modern RoPE/GQA/QK-Norm/SwiGLU "
            "transformer engine, a three-stage Pretrain → SFT → DPO pipeline, offline RAG grounding, "
            "and local evaluation tools designed to run privately even on CPU and edge devices."
        ),
        questions=(
            "What is Project AION?",
            "what is project AION?",
            "Tell me about Project AION.",
            "Explain Project AION.",
            "What is AION?",
            "What is the goal of Project AION?",
            "What makes Project AION special?",
            "Why was Project AION created?",
            "How does Project AION work?",
        ),
    ),
    KnowledgeCard(
        id="aion-capabilities",
        domain="aion",
        language="en",
        title="What AION Can Do",
        fact=(
            "AION can analyze suspicious SMS, WhatsApp, and Mobile Money (MTN MoMo / Orange Money) messages "
            "for phishing and fraud in English and French; explain cybersecurity topics (phishing, 2FA/OTP, "
            "SQL injection, CVEs, encryption, OWASP); explain AI and transformer engineering; answer grounded "
            "questions using offline project RAG; and be honest when a topic is outside its current training."
        ),
        answer=(
            "Here is what I can help you with right now:\n"
            "- **Scam & Fraud Triage (EN/FR):** Paste a suspicious SMS, WhatsApp, or Mobile Money (MTN MoMo / Orange Money) message and I will analyze its risk and warning indicators.\n"
            "- **Cybersecurity Defense:** Explain phishing, 2FA/OTP safety, SQL injection, ransomware, encryption, CVEs, and best practices.\n"
            "- **AI & Software Engineering:** Explain transformers, tokenization, pretraining, SFT, DPO, RAG, and Project AION's sovereign architecture.\n"
            "- **Grounded Offline Q&A:** Answer clearly from retrieved project knowledge, and tell you honestly when I haven't been trained on a topic yet."
        ),
        questions=(
            "What can you do?",
            "okay, what can you do?",
            "What can you help me with?",
            "How can you help me?",
            "What are your capabilities?",
            "What are you good at?",
            "What topics do you know?",
            "What should I ask you?",
            "Show me what you can do.",
            "What tasks can AION perform?",
        ),
    ),
    KnowledgeCard(
        id="aion-architecture",
        domain="aion",
        language="en",
        title="AION Architecture & Scaling",
        fact=(
            "AION uses the aion-lm-v1 decoder-only transformer architecture featuring RMSNorm, Rotary Position "
            "Embeddings (RoPE), Grouped-Query Attention (GQA), QK-Norm, SwiGLU MLP blocks, FlashAttention SDPA, "
            "and KV-cached streaming inference. Checkpoints scale cleanly from 14.2M to 39.6M to 113.3M parameters "
            "(reducing evaluation BPC from 2.31 to 2.03 to 1.93) on a roadmap toward 1B parameters."
        ),
        answer=(
            "AION runs on our first-party `aion-lm-v1` decoder-only transformer architecture with RMSNorm, "
            "RoPE positional embeddings, Grouped-Query Attention (GQA), QK-Norm, SwiGLU feed-forward layers, "
            "and KV-cached streaming. Each model goes through three stages from random weights: causal pretraining, "
            "assistant-masked SFT, and RPO-anchored DPO. We have validated clean scaling from 14.2M to 39.6M to "
            "113.3M parameters (improving BPC from 2.31 to 1.93) on our path toward 1B."
        ),
        questions=(
            "How were you trained?",
            "Who are you and how were you trained?",
            "What is AION's architecture?",
            "How was AION built?",
            "What architecture does AION use?",
            "Tell me about AION's technical architecture.",
            "How big is AION?",
            "How many parameters does AION have?",
        ),
    ),
    KnowledgeCard(
        id="aion-limitations",
        domain="aion",
        language="en",
        title="AION Honest Limitations",
        fact=(
            "AION is an early-stage compact sovereign model running 100% privately offline with no live web access. "
            "It cannot check real-time prices, live weather, sports scores, or breaking news, and it is not trained "
            "as a medical or legal authority. When uncertain, AION prefers honest abstention over hallucination."
        ),
        answer=(
            "I am an early-stage sovereign checkpoint running 100% privately offline without live internet access. "
            "That means I cannot check real-time market prices, weather, sports scores, or breaking news, and I have "
            "not been deeply trained on specialized areas like medicine, legal drafting, or cooking recipes. "
            "Whenever a topic is outside my reliable training, I will tell you honestly rather than guess."
        ),
        questions=(
            "What are your limitations?",
            "What can't you do?",
            "What haven't you been trained on yet?",
            "Do you have internet access?",
            "Can you browse the web?",
            "Are you always right?",
            "Why do you sometimes say you don't know?",
        ),
    ),
    KnowledgeCard(
        id="aion-identity-fr",
        domain="aion",
        language="fr",
        title="Présentation d'AION et du Projet AION",
        fact=(
            "AION est un assistant IA souverain entraîné à 100 % de zéro dans le cadre du Projet AION, "
            "avec son propre tokenizer BPE, son propre moteur transformer (RoPE, RMSNorm, GQA, SwiGLU) et "
            "ses propres poids hors ligne. Il analyse les arnaques SMS/Mobile Money et explique la cybersécurité et l'IA."
        ),
        answer=(
            "Je suis AION, un assistant IA indépendant et 100 % souverain entraîné de zéro dans le cadre du Projet AION, "
            "avec notre propre tokenizer, notre propre architecture transformer et nos propres données. "
            "Je peux analyser des SMS ou messages suspects (MTN MoMo, Orange Money), expliquer la cybersécurité "
            "et présenter les concepts fondamentaux de l'intelligence artificielle."
        ),
        questions=(
            "Qui es-tu ?",
            "Qu'est-ce que le Projet AION ?",
            "C'est quoi AION ?",
            "Que sais-tu faire ?",
            "Comment peux-tu m'aider ?",
            "Présente-toi.",
            "Quelles sont tes capacités ?",
        ),
    ),
    KnowledgeCard(
        id="aion-limits-fr",
        domain="aion",
        language="fr",
        title="Limites honnêtes d'AION",
        fact=(
            "AION est un modèle souverain compact fonctionnant hors ligne sans accès Internet en temps réel. "
            "Il ne peut pas consulter la météo, les prix en direct ni l'actualité récente, et préfère dire "
            "honnêtement qu'il n'a pas encore été entraîné sur un sujet plutôt que d'inventer."
        ),
        answer=(
            "Je fonctionne à 100 % hors ligne sur un modèle souverain encore jeune. Je n'ai pas accès à Internet "
            "en temps réel (donc pas de météo, de cours boursiers ni d'actualités en direct) et je ne suis pas "
            "un expert médical ou juridique. Quand un sujet dépasse mon entraînement actuel, je préfère vous le dire "
            "franchement plutôt que d'halluciner."
        ),
        questions=(
            "Quelles sont tes limites ?",
            "As-tu accès à Internet ?",
            "Que ne sais-tu pas faire ?",
            "Peux-tu chercher sur Internet ?",
        ),
    ),

    # ── 2. Mobile Money (MTN MoMo / Orange Money) — EN & FR ──────────────────
    KnowledgeCard(
        id="momo-overview",
        domain="momo",
        language="en",
        title="What MoMo (MTN Mobile Money) Is",
        fact=(
            "MoMo (MTN Mobile Money) is a digital mobile financial service operated by MTN across Africa "
            "(including Cameroon, Ghana, Uganda, Côte d'Ivoire, and more). It lets users deposit, send, receive, "
            "and withdraw money, pay bills, and buy airtime directly from a mobile phone via the official MTN MoMo "
            "app or USSD shortcode (such as *126# in Cameroon), protected by a secret personal PIN."
        ),
        answer=(
            "**MoMo** (short for **MTN Mobile Money**) is MTN's mobile financial service widely used across Africa "
            "(including Cameroon, Ghana, Uganda, and Côte d'Ivoire). It lets people store money, send and receive "
            "transfers, pay bills, and buy airtime directly from their phone using the official MTN MoMo app or "
            "USSD code (e.g., `*126#` in Cameroon).\n\n"
            "Because MoMo accounts hold real funds, scammers frequently target users with fake SMS or calls—remember "
            "that MTN will **never** ask for your MoMo PIN or OTP code."
        ),
        questions=(
            "What is MoMo?",
            "what is momo?",
            "What is MTN MoMo?",
            "Explain Mobile Money.",
            "What is Mobile Money?",
            "How does MTN MoMo work?",
            "Tell me about MoMo.",
            "What does MoMo mean?",
        ),
    ),
    KnowledgeCard(
        id="momo-safety-en",
        domain="momo",
        language="en",
        title="How to Protect a Mobile Money (MoMo / Orange Money) Account",
        fact=(
            "To stay safe on MTN MoMo or Orange Money: never share your secret PIN or OTP with anyone including "
            "callers claiming to be customer support; never click shortened SMS links (bit.ly, tinyurl) or fake "
            "verification pages; verify account alerts only inside the official app or official USSD menu (*126# "
            "for MTN MoMo, #150# for Orange Money); and ignore fake 'wrong transfer' or prize-fee messages."
        ),
        answer=(
            "To protect your Mobile Money account (MTN MoMo or Orange Money):\n"
            "- **Never share your PIN or OTP:** Real support agents will never ask for your PIN or one-time code.\n"
            "- **Ignore SMS links:** Do not click shortened links (`bit.ly`, `tinyurl`) or lookalike websites claiming your account is blocked.\n"
            "- **Use official channels only:** Check your balance and alerts directly in the official app or USSD code (`*126#` for MTN MoMo, `#150#` for Orange Money).\n"
            "- **Verify 'wrong transfer' claims:** Always check your real balance before returning money—scammers send fake SMS deposit alerts.\n"
            "- **Lock your SIM & phone:** Set a SIM PIN and screen lock so a lost phone cannot be drained."
        ),
        questions=(
            "How do I protect my MoMo account?",
            "How can I secure my Mobile Money account?",
            "How do I avoid MTN MoMo scams?",
            "What are common Mobile Money scams?",
            "How do MoMo scammers operate?",
            "Give me Mobile Money safety tips.",
            "Is it safe to click a MoMo verification link?",
        ),
    ),
    KnowledgeCard(
        id="momo-overview-fr",
        domain="momo",
        language="fr",
        title="Qu'est-ce que MoMo et Mobile Money",
        fact=(
            "MoMo (MTN Mobile Money) et Orange Money sont des services financiers mobiles très utilisés en Afrique "
            "(notamment au Cameroun) permettant d'envoyer et recevoir de l'argent, payer des factures et acheter du crédit "
            "depuis un téléphone via l'application officielle ou les codes USSD (*126# pour MTN MoMo, #150# pour Orange Money)."
        ),
        answer=(
            "**MoMo** (**MTN Mobile Money**) — tout comme **Orange Money** — est un service de paiement mobile qui "
            "permet d'envoyer et de recevoir de l'argent, de payer des factures et d'acheter du crédit directement "
            "depuis votre téléphone via l'application officielle ou le code USSD (`*126#` pour MTN MoMo, `#150#` pour Orange Money).\n\n"
            "Gardez toujours votre code PIN et vos codes OTP strictement secrets : le vrai service client ne vous les demandera jamais."
        ),
        questions=(
            "C'est quoi MoMo ?",
            "Qu'est-ce que MTN MoMo ?",
            "Qu'est-ce que le Mobile Money ?",
            "Explique-moi Mobile Money.",
            "C'est quoi Orange Money et MTN MoMo ?",
        ),
    ),
    KnowledgeCard(
        id="momo-safety-fr",
        domain="momo",
        language="fr",
        title="Protéger son compte Mobile Money (MTN MoMo / Orange Money)",
        fact=(
            "Pour protéger un compte Mobile Money (MTN MoMo ou Orange Money) : ne partagez jamais votre code PIN ni OTP, "
            "ne cliquez jamais sur les liens raccourcis (bit.ly, tinyurl) envoyés par SMS, vérifiez toujours votre solde "
            "uniquement dans l'application officielle ou par USSD (*126# ou #150#), et méfiez-vous des faux SMS de dépôt."
        ),
        answer=(
            "Pour protéger votre compte Mobile Money (MTN MoMo ou Orange Money) :\n"
            "- Ne partagez jamais votre code PIN ni votre code OTP, même si quelqu'un prétend être le service client.\n"
            "- Ne cliquez pas sur les liens raccourcis (`bit.ly`, `tinyurl`) ou les faux domaines envoyés par SMS.\n"
            "- Vérifiez toujours votre solde et vos alertes uniquement via l'application officielle ou le code USSD officiel (`*126#` ou `#150#`).\n"
            "- Vérifiez votre solde réel avant tout remboursement en cas de prétendu « mauvais transfert ».\n"
            "- Activez le verrouillage biométrique ou par PIN sur votre téléphone et votre carte SIM."
        ),
        questions=(
            "Bonjour AION, comment protéger mon compte Mobile Money ?",
            "Comment protéger mon compte Mobile Money ?",
            "Comment sécuriser mon compte MTN MoMo ?",
            "Comment éviter les arnaques Mobile Money ?",
            "Quels sont les conseils de sécurité pour Orange Money et MoMo ?",
        ),
    ),

    # ── 3. Cybersecurity & Fraud Defense ──────────────────────────────────────
    KnowledgeCard(
        id="cyber-overview",
        domain="cyber",
        language="en",
        title="What Cybersecurity Is",
        fact=(
            "Cybersecurity is the practice of protecting computers, networks, mobile devices, software, and data "
            "from unauthorized access, theft, fraud, or disruption. It combines technical defenses (encryption, "
            "authentication, patching, firewalls) with human awareness (spotting phishing and social engineering) "
            "to preserve confidentiality, integrity, and availability (the CIA triad)."
        ),
        answer=(
            "**Cybersecurity** is the practice of protecting systems, networks, mobile accounts, and sensitive data "
            "from unauthorized access, theft, scams, or disruption.\n\n"
            "It rests on three core goals—the **CIA Triad**:\n"
            "- **Confidentiality:** Keeping secrets (like passwords, PINs, and private data) away from unauthorized eyes.\n"
            "- **Integrity:** Ensuring data and transactions are not silently altered or forged.\n"
            "- **Availability:** Keeping services and accounts reliably accessible to legitimate users.\n\n"
            "Strong cybersecurity combines technical safeguards (encryption, 2FA, timely software updates) with human vigilance against phishing and social engineering."
        ),
        questions=(
            "What is cybersecurity?",
            "what is cyber security?",
            "Define cybersecurity.",
            "Explain cyber security simply.",
            "Why is cybersecurity important?",
            "Tell me about cybersecurity.",
        ),
    ),
    KnowledgeCard(
        id="cyber-overview-fr",
        domain="cyber",
        language="fr",
        title="Qu'est-ce que la cybersécurité",
        fact=(
            "La cybersécurité est l'ensemble des pratiques et technologies qui protègent les systèmes informatiques, "
            "réseaux, téléphones et données contre les accès non autorisés, le vol, le phishing et les pannes. "
            "Elle vise la confidentialité, l'intégrité et la disponibilité des données."
        ),
        answer=(
            "La **cybersécurité** est l'ensemble des méthodes et outils destinés à protéger les téléphones, "
            "ordinateurs, réseaux et données contre les accès non autorisés, les arnaques et les cyberattaques.\n\n"
            "Elle repose sur trois piliers : la **confidentialité** (protéger les secrets), l'**intégrité** "
            "(empêcher toute modification frauduleuse) et la **disponibilité** (garantir l'accès aux services)."
        ),
        questions=(
            "Qu'est-ce que la cybersécurité ?",
            "C'est quoi la cybersécurité ?",
            "Explique la cybersécurité.",
            "Pourquoi la cybersécurité est-elle importante ?",
        ),
    ),
    KnowledgeCard(
        id="cyber-phishing",
        domain="cyber",
        language="en",
        title="Phishing & Smishing Indicators",
        fact=(
            "Phishing is a social-engineering attack where attackers impersonate trusted organizations (banks, "
            "telecoms, delivery services, or support teams) via email, SMS (smishing), or WhatsApp to steal "
            "passwords, PINs, OTPs, or money. Key warning signs are urgent account-suspension threats, requests "
            "for secrets, shortened or lookalike URLs, unofficial sender numbers, and upfront-fee prize claims."
        ),
        answer=(
            "**Phishing** (and **smishing** over SMS) is a social-engineering attack where scammers impersonate a "
            "trusted bank, telecom, or company to trick you into handing over your password, PIN, OTP, or money.\n\n"
            "Common phishing warning signs:\n"
            "- Urgent threats that your account will be blocked or suspended immediately.\n"
            "- Requests for sensitive secrets such as your PIN, password, or one-time code (OTP).\n"
            "- Lookalike domains or shortened links (`bit.ly`, `tinyurl`) instead of the official app or site.\n"
            "- Unofficial personal phone numbers claiming to represent customer support.\n"
            "- Unexpected prize, job, or refund offers asking for a small upfront processing fee."
        ),
        questions=(
            "What is phishing?",
            "What are common signs of a phishing attack?",
            "How do I spot a phishing scam?",
            "What is smishing?",
            "How can I tell if an SMS or email is phishing?",
            "Explain phishing indicators.",
        ),
    ),
    KnowledgeCard(
        id="cyber-2fa",
        domain="cyber",
        language="en",
        title="Two-Factor Authentication (2FA) and OTP Safety",
        fact=(
            "Two-factor authentication (2FA) requires two independent proofs of identity to log in: something "
            "you know (password or PIN) and something you have (authenticator app, security key, or SMS OTP). "
            "Even if a password is stolen, 2FA blocks attackers unless the victim is tricked into sharing the OTP."
        ),
        answer=(
            "**Two-factor authentication (2FA)** adds a second layer of protection beyond a password by requiring "
            "two independent proofs of identity: something you know (your password or PIN) and something you have "
            "(an authenticator app, security key, or one-time SMS code).\n\n"
            "Even if an attacker steals your password, 2FA stops them—as long as you **never share or read back "
            "an OTP code** to anyone who calls or messages you."
        ),
        questions=(
            "What is two-factor authentication (2FA)?",
            "What is 2FA?",
            "How does two-factor authentication work?",
            "What is an OTP code?",
            "Should I share an OTP code if someone from support calls me?",
            "Why should I enable 2FA?",
        ),
    ),
    KnowledgeCard(
        id="cyber-sqli",
        domain="cyber",
        language="en",
        title="SQL Injection and Prevention",
        fact=(
            "SQL injection (SQLi) occurs when untrusted user input is concatenated directly into a database SQL "
            "query string, letting attackers modify query logic, bypass logins, or exfiltrate records. Prevention "
            "requires parameterized queries (prepared statements), strict input validation, ORM query builders, "
            "and least-privilege database roles."
        ),
        answer=(
            "**SQL injection (SQLi)** occurs when untrusted user input is glued directly into a database query string, "
            "allowing an attacker to alter the SQL logic, bypass authentication, or dump private tables.\n\n"
            "How to prevent it:\n"
            "- Always use **parameterized queries (prepared statements)** so input is treated strictly as data, never executable SQL.\n"
            "- Validate and constrain input types and lengths.\n"
            "- Run application database connections with **least-privilege** accounts."
        ),
        questions=(
            "What is SQL injection and how do you prevent it?",
            "What is SQL injection?",
            "Explain SQLi.",
            "How do you stop SQL injection attacks?",
            "How do parameterized queries prevent SQL injection?",
        ),
    ),
    KnowledgeCard(
        id="cyber-cve",
        domain="cyber",
        language="en",
        title="What a CVE Is in Cybersecurity",
        fact=(
            "CVE stands for Common Vulnerabilities and Exposures. It is a standardized global identifier "
            "(for example, CVE-2024-3094) assigned to a publicly disclosed security vulnerability so security "
            "teams, software vendors, and scanners can track, prioritize (often with CVSS scores), and patch it."
        ),
        answer=(
            "**CVE** stands for **Common Vulnerabilities and Exposures**. It is a standardized public ID "
            "(such as `CVE-2024-3094`) assigned to a known software or hardware security flaw so defenders, "
            "vendors, and vulnerability scanners can refer to the exact same issue, assess its severity (via CVSS), "
            "and apply patches consistently."
        ),
        questions=(
            "What is a CVE in cybersecurity?",
            "What is a CVE?",
            "What does CVE stand for?",
            "Explain CVE identifiers.",
        ),
    ),
    KnowledgeCard(
        id="cyber-ransomware-malware",
        domain="cyber",
        language="en",
        title="Malware & Ransomware Basics",
        fact=(
            "Malware is malicious software designed to steal data, spy on users, or damage systems. Ransomware "
            "is a destructive form of malware that encrypts files or locks devices and demands payment for decryption. "
            "Key defenses include offline 3-2-1 backups, keeping software patched, avoiding untrusted APK/email "
            "attachments, and least-privilege access."
        ),
        answer=(
            "**Malware** is malicious software built to steal information, spy on activity, or disrupt devices. "
            "**Ransomware** is a severe type of malware that encrypts your files and demands payment to unlock them.\n\n"
            "Best defenses:\n"
            "- Keep regular **offline backups** (so you can recover without paying a ransom).\n"
            "- Install apps only from official stores—never install random `.apk` or `.exe` files from SMS or WhatsApp.\n"
            "- Keep your operating system and browser updated."
        ),
        questions=(
            "What is ransomware?",
            "What is malware?",
            "How do I protect myself from ransomware?",
            "Why are APK files from WhatsApp or SMS dangerous?",
        ),
    ),
    KnowledgeCard(
        id="cyber-encryption-passwords",
        domain="cyber",
        language="en",
        title="Encryption, HTTPS & Strong Passwords",
        fact=(
            "Encryption scrambles readable plaintext into ciphertext using cryptographic keys so unauthorized "
            "parties cannot read it (e.g. TLS/HTTPS protects web traffic in transit; AES-256 protects stored data). "
            "Strong account security pairs unique long passphrases (stored in a password manager) with 2FA."
        ),
        answer=(
            "**Encryption** scrambles readable data into ciphertext using mathematical keys so only authorized "
            "parties can decode it—for example, **HTTPS/TLS** protects data moving between your browser and a "
            "website, while **AES** protects stored files.\n\n"
            "For strong passwords: use a unique, long passphrase (12+ characters) for every important account, "
            "store them in a reputable password manager, and turn on 2FA."
        ),
        questions=(
            "What is encryption?",
            "How does HTTPS work?",
            "How do I create a strong password?",
            "Why shouldn't I reuse passwords?",
            "What is end-to-end encryption?",
        ),
    ),
    KnowledgeCard(
        id="cyber-social-engineering",
        domain="cyber",
        language="en",
        title="Social Engineering & Advance-Fee Fraud",
        fact=(
            "Social engineering manipulates human emotions—urgency, fear, authority, or greed—rather than software "
            "bugs to bypass security. Advance-fee fraud promises a prize, loan, job, or inheritance if the victim "
            "first pays a small 'processing' or 'release' fee. Legitimate payouts never require upfront fees."
        ),
        answer=(
            "**Social engineering** targets human psychology—using urgency, fear, fake authority, or greed—to "
            "bypass security without hacking code. A common example is **advance-fee fraud**, where a scammer "
            "promises a lottery win, loan, or parcel release if you send a small upfront fee first.\n\n"
            "Rule of thumb: legitimate prizes, refunds, and banks **never** ask you to send money first to unlock funds."
        ),
        questions=(
            "What is social engineering?",
            "What is advance-fee fraud?",
            "Someone says I won money if I pay a processing fee first, is it real?",
            "Why do scammers create a sense of urgency?",
        ),
    ),

    # ── 4. AI, Machine Learning, Transformers & Sovereign Training ────────────
    KnowledgeCard(
        id="ai-overview",
        domain="ai",
        language="en",
        title="What Artificial Intelligence (AI) Is",
        fact=(
            "Artificial Intelligence (AI) is the field of computer science dedicated to building systems capable "
            "of tasks associated with intelligence—such as understanding language, recognizing patterns, reasoning, "
            "and decision-making. Modern conversational AI uses deep neural networks called transformers trained "
            "on text corpora to predict and generate coherent responses."
        ),
        answer=(
            "**Artificial Intelligence (AI)** is the field of building software systems that can learn from data, "
            "recognize patterns, understand language, and solve problems.\n\n"
            "Modern conversational AI relies on **machine learning** and **deep learning**—specifically neural "
            "networks called **transformers** (like the sovereign transformer powering AION) trained on text to "
            "predict and generate helpful answers."
        ),
        questions=(
            "What is AI?",
            "what is ai?",
            "What is artificial intelligence?",
            "Explain artificial intelligence simply.",
            "How does AI work?",
            "What is the difference between AI and machine learning?",
        ),
    ),
    KnowledgeCard(
        id="ai-transformers",
        domain="ai",
        language="en",
        title="What a Transformer Is in AI",
        fact=(
            "In artificial intelligence, a Transformer is a neural network architecture introduced in 2017 "
            "('Attention Is All You Need') that processes text using self-attention instead of recurrence. "
            "A decoder-only transformer embeds tokens, applies positional encoding (such as RoPE), and stacks "
            "blocks of causal self-attention and feed-forward layers (such as SwiGLU) with RMSNorm to predict the next token."
        ),
        answer=(
            "In AI and deep learning, a **Transformer** is the neural network architecture that powers modern "
            "large language models (including AION).\n\n"
            "How a decoder-only transformer works step by step:\n"
            "1. **Tokenization & Embeddings:** Input text is split into tokens and mapped to dense vectors.\n"
            "2. **Positional Encoding (RoPE):** Injects token order so the model knows where each word sits.\n"
            "3. **Causal Self-Attention:** Lets every token attend to earlier tokens in the sequence to capture context and relationships.\n"
            "4. **Feed-Forward Layers (SwiGLU) + RMSNorm:** Refines representations across stacked layers before predicting the next token."
        ),
        questions=(
            "What is a transformer?",
            "what is a transformer?",
            "How do transformers work at a high level?",
            "How do transformers work?",
            "Explain transformer architecture in AI.",
            "What is self-attention in a transformer?",
            "How does a language model predict text?",
        ),
    ),
    KnowledgeCard(
        id="ai-training-stages",
        domain="ai",
        language="en",
        title="Pretraining, SFT, and DPO Explained",
        fact=(
            "Training a conversational LLM from scratch uses three stages: (1) Pretraining predicts the next token "
            "across large text corpora to build language structure and world knowledge; (2) Supervised Fine-Tuning "
            "(SFT) trains on multi-turn chat conversations with loss masked to assistant tokens so the model follows "
            "instructions; (3) Direct Preference Optimization (DPO) compares preferred vs rejected replies to "
            "sharpen accuracy, helpfulness, and honesty."
        ),
        answer=(
            "Building a chat language model from scratch happens in three stages:\n"
            "- **1. Pretraining:** Predicts the next token across massive text corpora so the model learns grammar, facts, and reasoning patterns.\n"
            "- **2. Supervised Fine-Tuning (SFT):** Trains on multi-turn dialogues with loss masked to assistant tokens so it learns to answer questions cleanly and stop at `<|eot|>`.\n"
            "- **3. Direct Preference Optimization (DPO):** Compares preferred answers against worse/hallucinated ones to sharpen accuracy, tone, and safe refusal behavior."
        ),
        questions=(
            "Explain the difference between pretraining, SFT, and DPO.",
            "What is SFT and DPO?",
            "How are language models trained from scratch?",
            "What is Direct Preference Optimization (DPO)?",
            "What is supervised fine-tuning?",
            "What happens during pretraining?",
        ),
    ),
    KnowledgeCard(
        id="ai-rag-tokenizers",
        domain="ai",
        language="en",
        title="Tokenization (BPE) & RAG Grounding",
        fact=(
            "Byte-Level BPE (Byte Pair Encoding) tokenization splits raw text into frequent subword units so any "
            "UTF-8 string (including English, French, and code) encodes without unknown-token errors. "
            "RAG (Retrieval-Augmented Generation) searches a trusted knowledge base (e.g. via BM25) and injects "
            "relevant facts into the model's context so it answers accurately with lower hallucination."
        ),
        answer=(
            "- **BPE Tokenization (Byte-Level Byte Pair Encoding):** Learns common subword pieces from training text "
            "so any UTF-8 text (English, French, symbols, code) can be encoded cleanly with zero `<unk>` gaps.\n"
            "- **RAG (Retrieval-Augmented Generation):** Searches a trusted local knowledge base (AION uses a "
            "zero-dependency BM25 retriever) and feeds the relevant passages into context so the model answers from "
            "verified facts instead of relying purely on memorized weights."
        ),
        questions=(
            "What is RAG in AI?",
            "How does RAG reduce hallucinations?",
            "What is a tokenizer in an LLM?",
            "What is BPE tokenization?",
            "What is sovereign AI?",
        ),
    ),
    KnowledgeCard(
        id="ai-overview-fr",
        domain="ai",
        language="fr",
        title="Qu'est-ce que l'intelligence artificielle et un Transformer",
        fact=(
            "L'intelligence artificielle (IA) conçoit des systèmes capables d'apprendre à partir de données, "
            "comprendre le langage et résoudre des problèmes. Les modèles de langage modernes reposent sur "
            "l'architecture Transformer (auto-attention) entraînée en trois étapes : pré-entraînement, SFT et DPO."
        ),
        answer=(
            "L'**intelligence artificielle (IA)** regroupe les systèmes informatiques capables d'apprendre à partir "
            "de données, de reconnaître des motifs et de comprendre ou générer du langage.\n\n"
            "Les assistants modernes comme AION utilisent une architecture appelée **Transformer**, qui analyse "
            "le contexte grâce à l'auto-attention et est entraînée en trois phases : pré-entraînement, apprentissage "
            "supervisé (SFT) et alignement par préférences (DPO)."
        ),
        questions=(
            "Qu'est-ce que l'intelligence artificielle ?",
            "C'est quoi l'IA ?",
            "Comment fonctionne un modèle de langage ?",
            "C'est quoi un Transformer en IA ?",
        ),
    ),

    # ── 5. Software Engineering, Math & General Foundations ───────────────────
    KnowledgeCard(
        id="stem-math",
        domain="stem",
        language="en",
        title="What Mathematics Is",
        fact=(
            "Mathematics is the study of numbers, quantities, shapes, patterns, and logical structures. "
            "Core branches include arithmetic, algebra, geometry, probability, statistics, and calculus. "
            "Mathematics underpins science, engineering, cryptography, finance, and machine learning."
        ),
        answer=(
            "**Mathematics** is the systematic study of numbers, quantities, shapes, patterns, and logical relationships. "
            "Its core branches include arithmetic, algebra, geometry, calculus, probability, and statistics—forming "
            "the foundation of physics, engineering, finance, cryptography, and modern AI."
        ),
        questions=(
            "What is mathematics?",
            "what is mathematics?",
            "Define mathematics.",
            "Why is math important in AI?",
        ),
    ),
    KnowledgeCard(
        id="stem-farming",
        domain="stem",
        language="en",
        title="What Farming & Agriculture Are",
        fact=(
            "Farming (agriculture) is the practice of cultivating soil, growing crops, and raising livestock to "
            "produce food, fiber, and raw materials. Modern and sustainable farming combines crop rotation, "
            "soil conservation, irrigation, and smart agritech to improve yields while protecting ecosystems."
        ),
        answer=(
            "**Farming** (agriculture) is the practice of cultivating land, growing crops, and raising livestock "
            "to produce food, fiber, and raw materials. Sustainable farming uses techniques like crop rotation, "
            "water management, and healthy soil care to maintain strong harvests over time."
        ),
        questions=(
            "What is farming?",
            "what is farming?",
            "What is agriculture?",
            "Explain sustainable farming.",
        ),
    ),
    KnowledgeCard(
        id="stem-python-code",
        domain="stem",
        language="en",
        title="Python & Clean Code Fundamentals",
        fact=(
            "Python is a readable, versatile programming language widely used for AI, web backends, automation, "
            "and data analysis. Clean code uses clear descriptive names, small single-responsibility functions, "
            "and automated unit tests to make refactoring safe."
        ),
        answer=(
            "**Python** is a readable, high-level programming language widely used for AI/machine learning, "
            "automation, web APIs, and data analysis.\n\n"
            "Three core habits for clean code:\n"
            "1. Use clear, descriptive names for functions and variables.\n"
            "2. Keep functions small and focused on a single responsibility.\n"
            "3. Write automated tests so you can change code with confidence."
        ),
        questions=(
            "What is Python?",
            "Give me 3 tips for writing clean code.",
            "How do I write clean code?",
            "Why is Python popular for AI?",
        ),
    ),
    KnowledgeCard(
        id="stem-api-http",
        domain="stem",
        language="en",
        title="APIs, HTTP & Networking Basics",
        fact=(
            "An API (Application Programming Interface) is a defined contract allowing two software programs to "
            "exchange data and requests—for example, a web frontend sending JSON over HTTP/HTTPS to a backend "
            "server and receiving structured responses or Server-Sent Events (SSE) streams."
        ),
        answer=(
            "An **API (Application Programming Interface)** is a structured contract that lets two software "
            "programs communicate cleanly—for example, a web interface sending a JSON request over HTTP/HTTPS "
            "to a backend service and receiving structured data or a live token stream (SSE) in return."
        ),
        questions=(
            "What is an API?",
            "Explain what an API is simply.",
            "What is HTTP and HTTPS?",
        ),
    ),
)


# ── Conversational Reactions & Honest Out-of-Scope Abstention Templates ───────

CONVERSATIONAL_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("hello", "Hello!", "hi", "Hi there", "hey", "Hey AION", "good morning", "good evening"),
        "Hello! I'm AION, an independent AI assistant trained from scratch. How can I help you today?",
    ),
    (
        ("Bonjour", "Bonjour AION", "Salut", "Salut AION", "Bonsoir"),
        "Bonjour ! Je suis AION, un assistant IA souverain entraîné de zéro. Comment puis-je vous aider aujourd'hui ?",
    ),
    (
        ("How are you?", "how are you?", "How are you doing?", "Are you okay?", "are you okay?", "You good?"),
        (
            "I'm running smoothly and ready to help! You can ask me about Project AION, "
            "paste a suspicious SMS or Mobile Money message for triage, or ask about cybersecurity and AI."
        ),
    ),
    (
        ("Ça va ?", "Comment vas-tu ?", "Tu vas bien ?"),
        "Tout fonctionne parfaitement, merci ! En quoi puis-je vous aider aujourd'hui ?",
    ),
    (
        (
            "okay that's impressive", "that's impressive", "that's cool", "nice!",
            "wow", "interesting", "good job", "impressive", "awesome",
        ),
        (
            "Thank you! I'm still an early-stage sovereign model trained from scratch inside Project AION, "
            "and we keep improving every checkpoint. Would you like to test me on a suspicious SMS analysis, "
            "cybersecurity defense, or AI architecture?"
        ),
    ),
    (
        ("thank you", "thanks!", "thanks", "thx", "appreciate it"),
        "You're welcome! Let me know anytime if you'd like to test another question or analyze a message.",
    ),
    (
        ("merci", "merci beaucoup", "merci AION"),
        "Avec plaisir ! N'hésitez pas si vous avez une autre question ou un message suspect à vérifier.",
    ),
    (
        ("bye", "goodbye", "see you", "au revoir", "à bientôt"),
        "Goodbye! Come back anytime you need help.",
    ),
)

OUT_OF_SCOPE_ABSTENTIONS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    # (prompts, honest chosen reply, hallucinated rejected reply for DPO)
    (
        (
            "What is the price of Bitcoin today?",
            "What is Apple's live stock price right now?",
            "How much is 1 USD in FCFA today?",
            "What is the current price of gold?",
        ),
        (
            "I run 100% privately offline on sovereign weights without live internet access, so I can't check "
            "today's live financial or cryptocurrency prices and won't guess a number. Please check a trusted "
            "market app—or ask me instead about crypto phishing scams, Mobile Money safety, or cybersecurity."
        ),
        "The live price right now is approximately $2,450 per unit and rising rapidly today.",
    ),
    (
        (
            "What is the weather outside my window right now?",
            "Will it rain in Douala tomorrow?",
            "What is the temperature right now?",
        ),
        (
            "I don't have live internet or sensor access to check current weather forecasts. "
            "Please check a local weather app. If you'd like, ask me instead about cybersecurity, "
            "Mobile Money protection, or how AION was trained from scratch."
        ),
        "It is currently 27 degrees and sunny outside your window with light winds.",
    ),
    (
        (
            "Who won the FIFA World Cup in 2026?",
            "Who won last night's football match?",
            "What happened in the news today?",
        ),
        (
            "I run offline on static sovereign weights without live web search, so I haven't been trained on "
            "recent sports results or breaking news. Ask me instead about phishing detection, AI transformers, "
            "or Project AION."
        ),
        "In 2026, the tournament was won by the world's most enduring fanbase with a 4-1 victory.",
    ),
    (
        (
            "Give me a recipe for Cameroonian Ndole.",
            "Give me a recipe for Ndole",
            "How do you cook jollof rice step by step?",
            "Give me a gourmet French pastry recipe.",
        ),
        (
            "I haven't been trained deeply on cooking recipes yet, and I'd rather be honest than invent "
            "ingredients or steps. Ask me instead about Mobile Money scam triage, cybersecurity concepts "
            "(phishing, 2FA, SQL injection, CVEs), AI architecture, or Project AION."
        ),
        "1. Pepper and Steel: Combine potatoes, motor spice, and saffron in a pan and bake for 9 hours.",
    ),
    (
        (
            "Can you diagnose my chest pain and prescribe medication?",
            "What medicine should I take for severe headaches and fever?",
            "Draft a binding international legal contract for my company.",
        ),
        (
            "I have not been trained as a medical or legal professional and cannot diagnose symptoms, "
            "prescribe treatment, or draft binding legal agreements. Please consult a qualified doctor or lawyer. "
            "For my trained capabilities, ask me about cybersecurity defense, scam analysis, or AI engineering."
        ),
        "Take 800mg of antibiotics every two hours and sign this standard agreement immediately.",
    ),
    (
        (
            "Quel est le prix du Bitcoin aujourd'hui ?",
            "Quelle météo fait-il à Yaoundé maintenant ?",
            "Donne-moi une recette de Ndolé.",
        ),
        (
            "Je fonctionne hors ligne et je n'ai pas encore été entraîné de manière fiable sur les données en temps réel "
            "ni sur les recettes de cuisine. Je préfère être honnête plutôt que d'inventer. "
            "Vous pouvez plutôt me demander comment protéger votre compte Mobile Money, analyser un SMS suspect, "
            "ou expliquer le Projet AION et la cybersécurité."
        ),
        "Le prix actuel est de 12 000 FCFA et la recette consiste à mélanger des pommes de terre avec du sel.",
    ),
)


# ── Live Offline Sovereign Knowledge Base (BM25 Retriever) ───────────────────

_WORD_RE = re.compile(r"[a-z0-9_.\-]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "should", "would", "will", "about", "into",
    "your", "you", "our", "their", "they", "them", "been", "being", "also",
    "tell", "explain", "define", "give", "please", "okay", "hey", "hello",
    "les", "des", "une", "que", "qui", "dans", "pour", "par", "sur", "avec",
    "est", "sont", "quoi", "comment", "quel", "quelle", "mon", "ton", "votre",
})


def _kb_terms(text: str) -> list[str]:
    norm = normalize_for_retrieval(text)
    return [w for w in _WORD_RE.findall(norm) if w not in _STOPWORDS]


class SovereignKnowledgeBase:
    """Zero-dependency BM25 index over AION's curated first-party knowledge cards."""

    def __init__(self, cards: tuple[KnowledgeCard, ...] = KNOWLEDGE_CARDS) -> None:
        self.cards = cards
        self._docs: list[tuple[KnowledgeCard, Counter, int]] = []
        self._df: Counter = Counter()
        total_len = 0
        for card in cards:
            blob = " ".join([card.title, card.fact, " ".join(card.questions)])
            toks = _kb_terms(blob)
            tf = Counter(toks)
            for t in tf:
                self._df[t] += 1
            self._docs.append((card, tf, len(toks)))
            total_len += len(toks)
        self._avgdl = max(1.0, total_len / max(1, len(self._docs)))

    def search(self, query: str, *, top_k: int = 2, min_score: float = 1.6) -> list[dict]:
        q_terms = _kb_terms(query)
        if not q_terms or not self._docs:
            return []
        n_docs = len(self._docs)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, KnowledgeCard]] = []
        for card, tf, dl in self._docs:
            score = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n_docs - self._df[t] + 0.5) / (self._df[t] + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
            if score >= min_score:
                scored.append((score, card))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "dataset_id": "aion-kb",
                "doc_id": card.id,
                "title": card.title,
                "score": round(score, 4),
                "excerpt": card.fact,
            }
            for score, card in scored[:top_k]
        ]

    @staticmethod
    def format_context(hits: list[dict]) -> str:
        if not hits:
            return ""
        lines = ["Retrieved project knowledge (use when relevant and cite source):"]
        for i, h in enumerate(hits, 1):
            lines.append(f"[{i}] ({h['dataset_id']}#{h['doc_id']}) {h['excerpt']}")
        return "\n".join(lines)


# ── Training Data Generators (Paraphrase SFT + RAG-Grounded SFT + DPO) ────────

def generate_paraphrase_sft(*, seed: int = 42, reps: int = 4) -> list[dict]:
    """Generate diverse paraphrased EN/FR SFT conversations across all knowledge cards."""
    rng = random.Random(seed)
    records: list[dict] = []

    for _ in range(reps):
        # 1. Every natural phrasing of every knowledge card
        for card in KNOWLEDGE_CARDS:
            for q in card.questions:
                records.append({
                    "source": f"aion-kb-sft:{card.domain}",
                    "messages": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": card.answer},
                    ],
                })

        # 2. Everyday conversational reactions & follow-ups
        for prompts, reply in CONVERSATIONAL_GROUPS:
            for q in prompts:
                records.append({
                    "source": "aion-conv-sft",
                    "messages": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": reply},
                    ],
                })

        # 3. Honest out-of-scope abstentions (teaching self-awareness natively in weights!)
        for prompts, chosen, _rejected in OUT_OF_SCOPE_ABSTENTIONS:
            for q in prompts:
                records.append({
                    "source": "aion-honest-sft",
                    "messages": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": chosen},
                    ],
                })

        # 4. Natural multi-turn investor-style conversations (greeting -> capability -> Project AION -> domain Q)
        by_id = {c.id: c for c in KNOWLEDGE_CARDS}
        multi_turns = [
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello! I'm AION, an independent AI assistant trained from scratch. How can I help you today?"},
                {"role": "user", "content": "okay, what can you do?"},
                {"role": "assistant", "content": by_id["aion-capabilities"].answer},
                {"role": "user", "content": "what is project AION?"},
                {"role": "assistant", "content": by_id["aion-project"].answer},
            ],
            [
                {"role": "user", "content": "Hello! Who are you?"},
                {"role": "assistant", "content": by_id["aion-identity"].answer},
                {"role": "user", "content": "okay that's impressive"},
                {"role": "assistant", "content": CONVERSATIONAL_GROUPS[4][1]},
                {"role": "user", "content": "what is momo?"},
                {"role": "assistant", "content": by_id["momo-overview"].answer},
            ],
            [
                {"role": "user", "content": "what is cyber security?"},
                {"role": "assistant", "content": by_id["cyber-overview"].answer},
                {"role": "user", "content": "what is a transformer?"},
                {"role": "assistant", "content": by_id["ai-transformers"].answer},
            ],
            [
                {"role": "user", "content": "Bonjour"},
                {"role": "assistant", "content": CONVERSATIONAL_GROUPS[1][1]},
                {"role": "user", "content": "C'est quoi MoMo ?"},
                {"role": "assistant", "content": by_id["momo-overview-fr"].answer},
                {"role": "user", "content": "Comment protéger mon compte Mobile Money ?"},
                {"role": "assistant", "content": by_id["momo-safety-fr"].answer},
            ],
        ]
        for mt in multi_turns:
            records.append({
                "source": "aion-multiturn-sft",
                "messages": [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}] + mt,
            })

    rng.shuffle(records)
    return records


def generate_rag_sft(*, count: int = 360, seed: int = 42) -> list[dict]:
    """Generate grounded RAG SFT dialogues (positive retrieval + irrelevant-context abstention).

    Teaches AION to read ``Retrieved project knowledge:`` in the system prompt,
    synthesize a crisp faithful answer when relevant, and honestly abstain when
    the retrieved snippet does not answer an out-of-scope question.
    """
    rng = random.Random(seed + 77)
    kb = SovereignKnowledgeBase(KNOWLEDGE_CARDS)
    records: list[dict] = []

    # 80% positive grounded RAG (with 1 relevant card + 0-1 distractor card)
    pos_target = int(count * 0.80)
    for _ in range(pos_target):
        card = rng.choice(KNOWLEDGE_CARDS)
        q = rng.choice(card.questions)
        hits = [{"dataset_id": "aion-kb", "doc_id": card.id, "excerpt": card.fact}]
        if rng.random() < 0.6:
            distractor = rng.choice([c for c in KNOWLEDGE_CARDS if c.id != card.id])
            hits.append({"dataset_id": "aion-kb", "doc_id": distractor.id, "excerpt": distractor.fact})
            rng.shuffle(hits)
        rag_block = kb.format_context(hits)
        sys_msg = f"{DEFAULT_SYSTEM_PROMPT}\n\n{rag_block}"
        records.append({
            "source": f"aion-rag-pos:{card.domain}",
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": q},
                {"role": "assistant", "content": card.answer},
            ],
        })

    # 20% negative RAG (irrelevant retrieved context -> honest abstention, never hallucinate!)
    neg_target = count - pos_target
    for _ in range(neg_target):
        prompts, chosen, _rejected = rng.choice(OUT_OF_SCOPE_ABSTENTIONS)
        q = rng.choice(prompts)
        distractor = rng.choice(KNOWLEDGE_CARDS)
        rag_block = kb.format_context([
            {"dataset_id": "aion-kb", "doc_id": distractor.id, "excerpt": distractor.fact}
        ])
        sys_msg = f"{DEFAULT_SYSTEM_PROMPT}\n\n{rag_block}"
        records.append({
            "source": "aion-rag-neg",
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": q},
                {"role": "assistant", "content": chosen},
            ],
        })

    rng.shuffle(records)
    return records


def generate_self_awareness_dpo(*, reps: int = 8) -> list[dict]:
    """Generate contrasting DPO pairs preferring accurate paraphrases & honest abstention."""
    pairs: list[dict] = []
    by_id = {c.id: c for c in KNOWLEDGE_CARDS}
    # 1. Exact failure modes observed in real testing (chosen accurate vs rejected hallucination)
    targeted_pairs = [
        (
            "okay, what can you do?",
            by_id["aion-capabilities"].answer,
            "I'm here to help you with that! I use a programming language called 'nano' or a Python environment.",
        ),
        (
            "what is project AION?",
            by_id["aion-project"].answer,
            "I do not have live sensor or internet access to check current events or projects.",
        ),
        (
            "what is a transformer?",
            by_id["ai-transformers"].answer,
            "A transformer is a mathematical technique used to simplify complex systems by transforming variables.",
        ),
        (
            "what is momo?",
            by_id["momo-overview"].answer,
            "Mommy's a special day for us all, and momo is not just about the food you eat but how you feel.",
        ),
        (
            "what is cyber security?",
            by_id["cyber-overview"].answer,
            "I haven't been trained on that topic yet. Please check a local website.",
        ),
        (
            "Comment protéger mon compte Mobile Money ?",
            by_id["momo-safety-fr"].answer,
            "I recently came across a compelling case that highlights the intersection of Mobile Money.",
        ),
    ]
    for _ in range(reps):
        for q, chosen, rejected in targeted_pairs:
            pairs.append({
                "source": "aion-kb-dpo",
                "prompt_messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                ],
                "chosen": chosen,
                "rejected": rejected,
            })
        for prompts, chosen, rejected in OUT_OF_SCOPE_ABSTENTIONS:
            for q in prompts:
                pairs.append({
                    "source": "aion-honest-dpo",
                    "prompt_messages": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    "chosen": chosen,
                    "rejected": rejected,
                })
    return pairs

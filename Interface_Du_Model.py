import time
import joblib as jb
import numpy as np
import pandas as pd
import shap
import streamlit as st


# 1. CONFIGURATION DE LA PAGE STREAMLIT

st.set_page_config(
    page_title="RiskShield AI - Détection de Fraudes",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Chargement du modèle XGBoost et du Scaler
model = jb.load("model/model_fraude.joblib")
scaler = jb.load("algo/fraude.joblib")


# 2.  CSS (THEME SOMBRE ET BOUTON LUMINEUX AVEC EFFET GLOW)

st.markdown(
    """<style>
/* Fond principal sombre pour toute l'application */
.stApp {
    background-color: #080d19 !important;
}

/* Style des blocs conteneurs (fond bleu nuit #0d1527) */
div[data-testid="stForm"],
.card-box {
    background-color: #0d1527 !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 20px !important;
    margin-bottom: 20px !important;
}

/* Titres principaux */
.main-title { font-size: 38px; font-weight: bold; color: white; margin-bottom: 5px; }
.subtitle { font-size: 16px; color: #6B7280; margin-bottom: 30px; }

/* FORÇAGE DU BOUTON EN PLEINE LARGEUR AVEC EFFET NÉON / GLOW */
div[data-testid="stFormSubmitButton"] {
    width: 100% !important;
}

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #2D7FF9, #00F2FE) !important;
    color: white !important;
    border: 1.5px solid #00F2FE !important;
    border-radius: 10px !important;
    font-weight: bold !important;
    font-size: 16px !important;
    width: 100% !important;
    padding: 14px 0px !important;
    cursor: pointer !important;
    
    /* EFFET DE LUMIÈRE (GLOW) AUTOUR DU BOUTON */
    box-shadow: 0 0 18px rgba(45, 127, 249, 0.5), 0 0 30px rgba(0, 242, 254, 0.2) !important;
    transition: all 0.3s ease-in-out !important;
}

/* EFFET DE SURVOL (HOVER) : La lumière s'intensifie */
div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, #1565C0, #00C6FF) !important;
    border-color: #ffffff !important;
    color: white !important;
    
    /* Intensification du halo lumineux au survol */
    box-shadow: 0 0 25px rgba(0, 242, 254, 0.8), 0 0 45px rgba(45, 127, 249, 0.6) !important;
    transform: translateY(-1px) !important;
}

/* Cartes de résultats (Alerte / Normal) */
.result-card {
    border-radius: 12px;
    padding: 20px;
    display: flex;
    align-items: center;
    position: relative;
}
.result-card.success {
    background-color: rgba(16, 185, 129, 0.08) !important;
    border: 1px solid #10B981 !important;
}
.result-card.danger {
    background-color: rgba(239, 68, 68, 0.08) !important;
    border: 1px solid #EF4444 !important;
}
</style>""",
    unsafe_allow_html=True,
)

# 3. BARRE LATÉRALE (SIDEBAR)

with st.sidebar:
    st.markdown(
        """<div style="display: flex; align-items: center; gap: 12px; margin-bottom: 25px; padding-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.08);">
    <div style="
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(0, 242, 254, 0.08));
        border: 1.5px solid #10B981;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.4);
        border-radius: 12px;
        padding: 7px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    ">
        <svg width="45" height="45" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="sidebarGreenGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#00F2FE"/>
                    <stop offset="60%" stop-color="#10B981"/>
                    <stop offset="100%" stop-color="#059669"/>
                </linearGradient>
            </defs>
            <path d="M20 2L5 8.5v12c0 10.5 6.5 16.5 15 18.5 8.5-2 15-8 15-18.5V8.5L20 2z" stroke="url(#sidebarGreenGrad)" stroke-width="3" stroke-linejoin="round" fill="rgba(13, 21, 39, 0.7)"/>
            <path d="M13 20l5 5 9-9" stroke="#10B981" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    </div>
    <div>
        <div style="color: #ffffff; font-weight: 800; font-size: 1.25rem; line-height: 1.1; letter-spacing: 0.5px;">Shield <span style="color: #10B981;">AI</span></div>
        <div style="color: #94a3b8; font-size: 0.75rem; font-weight: 500; margin-top: 3px;">Détection & Anti-Fraude</div>
    </div>
</div>

<div class="card-box">
    <div style="color: #38bdf8; font-size: 1.15rem; font-weight: 700; margin-bottom: 12px;">À propos du modèle</div>
    <div style="font-size: 0.82rem; line-height: 1.45; color: #94a3b8; margin-bottom: 16px;">
        Ce modèle d'IA détecte les transactions potentiellement frauduleuses en se basant sur l'analyse de 12 indicateurs clés.
    </div>
    <div style="color: #38bdf8; font-size: 0.85rem; font-weight: 600;">Modèle</div>
    <div style="color: #ffffff; font-size: 0.95rem; font-weight: 500; margin-bottom: 10px;">XGBoost</div>
    <div style="color: #38bdf8; font-size: 0.85rem; font-weight: 600;">Performances (Test)</div>
    <div style="color: #10b981; font-size: 0.87rem; font-weight: 700; margin-top: 2px;">Précision Globale : 99 %</div>
    <div style="color: #10b981; font-size: 0.87rem; font-weight: 700; margin-top: 2px;">Taux de Détection : 100 %</div>
    <div style="color: #10b981; font-size: 0.87rem; font-weight: 700; margin-top: 2px;">Qualité Alertes : 92 %</div>
    <div style="color: #10b981; font-size: 0.87rem; font-weight: 700; margin-top: 2px;">Équilibre : 96 %</div>
</div>

<div class="card-box">
    <div style="color: #38bdf8; font-size: 1.15rem; font-weight: 700; margin-bottom: 16px;">Légende des risques</div>
    <div style="margin-bottom: 14px;">
        <div style="color: #10b981; font-weight: 700; font-size: 0.9rem;">🟢 Faible</div>
        <div style="color: #64748b; font-size: 0.8rem; margin-top: 2px;">Transaction légitime</div>
    </div>
    <div>
        <div style="color: #ef4444; font-weight: 700; font-size: 0.9rem;">🔴 Élevé</div>
        <div style="color: #64748b; font-size: 0.8rem; margin-top: 2px;">Transaction suspecte</div>
    </div>
</div>""",
        unsafe_allow_html=True,
    )


# 4. EN-TÊTE PRINCIPAL

st.markdown(
    """
    <div style="display: flex; align-items: center; gap: 20px; margin-bottom: 12px;">
        <div style="
            background: linear-gradient(135deg, rgba(45, 127, 249, 0.25), rgba(0, 242, 254, 0.08));
            border: 2px solid #2D7FF9;
            box-shadow: 0 0 20px rgba(45, 127, 249, 0.4);
            border-radius: 16px;
            padding: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
        ">
            <svg width="68" height="68" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="shieldGradLarge" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#00F2FE"/>
                        <stop offset="50%" stop-color="#2D7FF9"/>
                        <stop offset="100%" stop-color="#7C3AED"/>
                    </linearGradient>
                </defs>
                <path d="M20 2L5 8.5v12c0 10.5 6.5 16.5 15 18.5 8.5-2 15-8 15-18.5V8.5L20 2z" stroke="url(#shieldGradLarge)" stroke-width="3" stroke-linejoin="round" fill="rgba(13, 21, 39, 0.7)"/>
                <path d="M13 20l5 5 9-9" stroke="#00F2FE" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        </div>
        <span class="main-title" style="font-size: 40px; line-height: 1.1;">Centre d'Analyse et de Surveillance des Transactions</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">Évaluez le niveau de risque d\'une opération'
    " financière en temps réel grâce à notre modèle de détection"
    " prédictive.</div>",
    unsafe_allow_html=True,
)

# 5. FORMULAIRE DE SAISIE DE TRANSACTION

with st.form("transaction_form"):
    st.markdown('<h3 style="color:#2D7FF9; margin-bottom:25px; font-weight:700;">📄 Informations sur la transaction</h3>', unsafe_allow_html=True)

    # ÉTAPE 1 DE SAISIE : Ligne 1 des variables numériques
    c1, c2, c3 = st.columns(3)
    with c1:
        montant_transaction_eur = st.number_input("Montant de la transaction (EUR)", min_value=0.0, value=45.0)
        solde_avant_transaction_eur = st.number_input("Solde avant transaction (EUR)", min_value=0.0, value=1250.0)
        age_client = st.number_input("Âge du client", min_value=18, max_value=120, value=35)

    with c2:
        heure_transaction = st.number_input("Heure de la transaction", min_value=0, max_value=23, value=14, step=1)
        duree_session_sec = st.number_input("Durée de la session (secondes)", min_value=0, value=120)
        nb_transactions_24h = st.number_input("Nombre de transactions (dernières 24h)", min_value=0, value=2)

    with c3:
        ratio_montant_moyenne_30j = st.number_input("Ratio Montant Moyen (30j)", min_value=0.0, value=1.1)
        distance_domicile_km = st.number_input("Distance au domicile (KM)", min_value=0.0, value=4.5)
        score_risque_interne = st.number_input("Score du risque interne (/100)", min_value=0.0, value=4.5)

    # ÉTAPE 2 DE SAISIE : Ligne 2 des variables catégorielles (Menus déroulants)
    c1, c2, c3 = st.columns(3)
    with c1:
        type_transaction = st.selectbox("Type de transaction", ["retrait_dab", "paiement_cb", "abonnement", "crypto", "virement", "virement_professionnel", "paiement_en_ligne", "prélèvement"])
    with c2:
        pays_transaction = st.selectbox("Pays d'origine", ["france", "espagne", "belgique", "ukraine", "pays-bas", "roumanie", "suisse", "chine", "nigeria", "allemagne", "maroc", "usa", "luxembourg", "russie"])
    with c3:
        canal_transaction = st.selectbox("Canal utilisé", ["carte_bancaire_physique", "dab", "agence", "application_mobile", "virement_sepa", "site_web", "api", "téléphone"])

    # ÉTAPE 3 : BOUTON DE SOUMISSION PLEINE LARGEUR
    submit = st.form_submit_button("🛡️ Évaluer le Risque de la Transaction", use_container_width=True)


# 6. TRAITEMENT DE PRÉDICTION ET AFFICHAGE DES RÉSULTATS

if submit:
    with st.spinner("Analyse comportementale en cours..."):
        time.sleep(0.8)

        # Formatage des entrées brutes
        raw_input = {
            "montant_transaction_eur": montant_transaction_eur,
            "heure_transaction": heure_transaction,
            "duree_session_sec": duree_session_sec,
            "nb_transactions_24h": nb_transactions_24h,
            "distance_domicile_km": distance_domicile_km,
            "solde_avant_transaction_eur": solde_avant_transaction_eur,
            "age_client": age_client,
            "score_risque_interne": score_risque_interne,
            "ratio_montant_moyenne_30j": ratio_montant_moyenne_30j,
            f"type_transaction_{type_transaction}": 1,
            f"pays_transaction_{pays_transaction}": 1,
            f"canal_transaction_{canal_transaction}": 1
        }

        # Alignement exact des colonnes attendues par le Scaler
        ordre_colonnes = [
            "montant_transaction_eur", "heure_transaction", "duree_session_sec", "nb_transactions_24h",
            "distance_domicile_km", "solde_avant_transaction_eur", "age_client", "score_risque_interne",
            "ratio_montant_moyenne_30j", "type_transaction_abonnement", "type_transaction_crypto",
            "type_transaction_paiement_cb", "type_transaction_paiement_en_ligne", "type_transaction_prélèvement",
            "type_transaction_retrait_dab", "type_transaction_virement", "type_transaction_virement_professionnel",
            "pays_transaction_allemagne", "pays_transaction_belgique", "pays_transaction_chine",
            "pays_transaction_espagne", "pays_transaction_france", "pays_transaction_luxembourg",
            "pays_transaction_maroc", "pays_transaction_nigeria", "pays_transaction_pays-bas",
            "pays_transaction_roumanie", "pays_transaction_russie", "pays_transaction_suisse",
            "pays_transaction_ukraine", "pays_transaction_usa", "canal_transaction_agence",
            "canal_transaction_api", "canal_transaction_application_mobile", "canal_transaction_carte_bancaire_physique",
            "canal_transaction_dab", "canal_transaction_site_web", "canal_transaction_téléphone",
            "canal_transaction_virement_sepa"
        ]

        data = pd.DataFrame([raw_input]).reindex(columns=ordre_colonnes, fill_value=0)

        # Prédiction Machine Learning
        start_time = time.time()
        data_scaled = scaler.transform(data)
        prediction = model.predict(data_scaled)[0]
        probabilites = model.predict_proba(data_scaled)[0][1]
        execution_time = time.time() - start_time

        # Configuration visuelle du résultat
        is_fraud = (prediction == 1)
        res_cfg = {
            "class": "danger" if is_fraud else "success",
            "color": "#EF4444" if is_fraud else "#10B981",
            "title": "TRANSACTION SUSPECTE DÉTECTÉE" if is_fraud else "TRANSACTION LÉGITIME CONFORME",
            "label_prob": "Indice de certitude" if is_fraud else "Risque calculé",
            "statut": "Bloquée pour examen." if is_fraud else "Approuvée et exécutée.",
            "badge": "Risque Élevé" if is_fraud else "Risque faible",
            "icon": "M13 14H11V9H13M13 18H11V16H13M1 21H23L12 2L1 21Z" if is_fraud else "M9,20.42L2.79,14.21L5.62,11.38L9,14.77L18.88,4.88L21.71,7.71L9,20.42Z"
        }

        # Carte de diagnostic principal 
        st.markdown(
    f"""<div class="card-box">
<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
<svg style="width: 20px; height: 20px; fill: #2D7FF9;" viewBox="0 0 24 24"><path d="M19,3H5C3.89,3 3,3.89 3,5V19C3,20.11 3.89,21 5,21H19C20.11,21 21,20.11 21,19V5C21,3.89 20.11,3 19,3M19,19H5V5H19V19M17,12H15V17H17V12M13,7H11V17H13V7M9,10H7V17H9V10Z"/></svg>
<span style="color: #2D7FF9; font-size: 16px; font-weight: 700;">Résultat du diagnostic</span>
</div>
<div class="result-card {res_cfg['class']}" style="position: relative; display: flex; align-items: center; justify-content: space-between;">
<div style="display: flex; align-items: center; gap: 20px; width: 100%;">
<div style="background: rgba(255,255,255,0.05); border: 2px solid {res_cfg['color']}; box-shadow: 0 0 12px {res_cfg['color']}; border-radius: 50%; width: 55px; height: 55px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
<svg style="width: 30px; height: 30px; fill: {res_cfg['color']};" viewBox="0 0 24 24"><path d="{res_cfg['icon']}"/></svg>
</div>
<div style="flex-grow: 1;">
<div style="color: {res_cfg['color']}; font-weight: 800; font-size: 16px; margin-bottom: 12px; letter-spacing: 0.5px; text-transform: uppercase;">{res_cfg['title']}</div>
<div style="display: flex; gap: 40px;">
<div>
<span style="color: #9CA3AF; font-size: 12px; display: block; margin-bottom: 4px;">{res_cfg['label_prob']}</span>
<span style="color: {res_cfg['color']}; font-size: 26px; font-weight: 800;">{probabilites*100:.2f} %</span>
</div>
<div style="border-left: 1px solid rgba(255, 255, 255, 0.1); padding-left: 30px;">
<span style="color: #9CA3AF; font-size: 12px; display: block; margin-bottom: 4px;">Statut</span>
<span style="color: #FFFFFF; font-size: 14px; font-weight: 600;">{res_cfg['statut']}</span>
</div>
</div>
</div>
</div>
<div style="position: absolute; top: 18px; right: 18px; background: rgba(255,255,255,0.05); border: 1px solid {res_cfg['color']}; color: {res_cfg['color']}; padding: 6px 14px; border-radius: 8px; font-size: 12px; font-weight: 700;">{res_cfg['badge']}</div>
</div>
</div>""",
        unsafe_allow_html=True,
)           
        col1, col2 = st.columns(2)

        # Calcul des valeurs SHAP
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(data_scaled)
        vals = shap_values[1][0] if isinstance(shap_values, list) else (shap_values.values[0] if hasattr(shap_values, "values") else shap_values[0])
        dict_shap = dict(zip(data.columns, vals))

        mes_features = [
            ("montant_transaction_eur", "Montant de la transaction"),
            ("distance_domicile_km", "Distance au domicile"),
            ("heure_transaction", "Heure de la transaction"),
            ("nb_transactions_24h", "Nombre de transactions (24h)"),
            ("score_risque_interne", "Score du risque interne"),
            ("ratio_montant_moyenne_30j", "Ratio montant moyen (30j)"),
        ]

        # CARTE SHAP (COLONNE 1)
        with col1:
            shap_html = (
                '<div class="card-box">'
                '<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">'
                '<svg style="width: 20px; height: 20px; fill: #2D7FF9;" viewBox="0 0 24 24"><path d="M19 3H5C3.9 3 3 3.9 3 5V19C3 20.1 3.9 21 5 21H19C20.1 21 21 20.1 21 19V5C21 3.9 20.1 3 19 3M9 17H7V10H9V17M13 17H11V7H13V17M17 17H15V12H17V17Z"/></svg>'
                '<span style="color: #2D7FF9; font-size: 16px; font-weight: 700;">Explication du modèle (Top facteurs)</span>'
                '</div>'
            )
            for col_name, nom_affiche in mes_features:
                val_shap = dict_shap.get(col_name, 0)
                pct = min(abs(val_shap) * 100, 100)
                couleur = "#EF4444" if val_shap > 0 else "#10B981"
                shap_html += (
                    f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; font-size: 12px;">'
                    f'<span style="color: #D1D5DB; width: 45%;">{nom_affiche}</span>'
                    f'<div style="background-color: rgba(255,255,255,0.05); border-radius: 4px; width: 38%; height: 8px; overflow: hidden;">'
                    f'<div style="background-color: {couleur}; width: {pct:.0f}%; height: 100%; border-radius: 4px;"></div>'
                    f'</div>'
                    f'<span style="color: #9CA3AF; width: 14%; text-align: right;">{val_shap:+.2f}</span>'
                    f'</div>'
                )
            shap_html += (
                '<div style="margin-top: 15px; font-size: 11px; color: #6B7280; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 8px; line-height: 1.6;">'
                '<div>ⓘ Valeurs négatives = indicateurs rassurants</div>'
                '<div>ⓘ Valeurs positives = indicateurs de risque</div>'
                '</div></div>'
            )
            st.markdown(shap_html, unsafe_allow_html=True)

        # CARTE DÉTAILS DE L'ÉVALUATION (COLONNE 2)
        with col2:
            prob_val = float(probabilites) * 100
            metrics_data = [
                ("Probabilité de fraude", f"{prob_val:.2f} %".replace(".", ","), "#FFFFFF", "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"),
                ("Niveau de risque", res_cfg["badge"].replace("Risque ", ""), res_cfg["color"], "M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z"),
                ("Confiance du modèle", f"{max(prob_val, 100 - prob_val):.1f} %".replace(".", ","), "#FFFFFF", "M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"),
                ("Cluster prédit", "1 - Transactions suspectes" if is_fraud else "0 - Transactions normales", "#FFFFFF", "M16 11c1.66 0 2.99-1.34 2.99-3S17.66 5 16 5c-1.66 0-3 1.34-3 3s1.34 3 3 3zm-8 0c1.66 0 2.99-1.34 2.99-3S9.66 5 8 5C6.34 5 5 6.34 5 8s1.34 3 3 3zm0 2c-2.33 0-7 1.17-7 3.5V19h14v-2.5c0-2.33-4.67-3.5-7-3.5z"),
                ("Temps de traitement", f"{execution_time:.2f} s".replace(".", ","), "#FFFFFF", "M11.99 2C6.47 2 2 6.48 2 12s4.47 10 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2zM12 20c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8zm.5-13H11v6l5.25 3.15.75-1.23-4.5-2.67z")
            ]

            details_html = (
                '<div class="card-box">'
                '<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">'
                '<svg style="width: 20px; height: 20px; fill: #2D7FF9;" viewBox="0 0 24 24"><path d="M12 2C6.49 2 2 6.49 2 12s4.49 10 10 10 10-4.49 10-10S17.51 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8zm3-8c0 1.66-1.34 3-3 3s-3-1.34-3-3 1.34-3 3-3 3 1.34 3 3z"/></svg>'
                '<span style="color: #2D7FF9; font-size: 16px; font-weight: 700;">Détails de l\'évaluation</span>'
                '</div>'
            )
            for idx, (lbl, val, col, svg) in enumerate(metrics_data):
                border_style = "" if idx == len(metrics_data) - 1 else "border-bottom: 1px dashed rgba(255, 255, 255, 0.1);"
                details_html += (
                    f'<div style="display: flex; justify-content: space-between; align-items: center; padding: 10px 0; {border_style}">'
                    f'<div style="display: flex; align-items: center; gap: 10px;">'
                    f'<svg style="width: 16px; height: 16px; fill: #9CA3AF;" viewBox="0 0 24 24"><path d="{svg}"/></svg>'
                    f'<span style="color: #9CA3AF; font-size: 13px;">{lbl}</span>'
                    f'</div>'
                    f'<span style="color: {col}; font-size: 13px; font-weight: 600;">{val}</span>'
                    f'</div>'
                )
            details_html += '</div>'
            st.markdown(details_html, unsafe_allow_html=True)


# 7. PIED DE PAGE (AVERTISSEMENT)

st.markdown(
    """<div class="card-box">
<div style="display: flex; align-items: flex-start; gap: 12px; padding: 2px 0;">
    <svg style="width: 22px; height: 22px; fill: #2D7FF9; flex-shrink: 0; margin-top: 2px;" viewBox="0 0 24 24">
        <path d="M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z"/>
    </svg>
    <div style="font-size: 13px; line-height: 1.5;">
        <span style="color: #2D7FF9; font-weight: 700;">Avertissement : </span>
        <span style="color: #E5E7EB;">Ce système aide à la prise de décision mais ne remplace pas l'expertise humaine.</span>
        <div style="color: #E5E7EB; margin-top: 2px;">En cas de doute, veuillez soumettre la transaction à une revue manuelle.</div>
    </div>
</div>
</div>""",
    unsafe_allow_html=True,
)
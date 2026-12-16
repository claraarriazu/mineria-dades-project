# Defensa ETR · 17 de desembre

[PowerPoint editable](Defensa_ETR.pptx) · [PDF per revisar](Defensa_ETR.pdf) · [Resultats i configuracions](Registre_ETR.md)

Editeu **Defensa_ETR.pptx** amb PowerPoint. Les notes de cada diapositiva inclouen el guió, el temps i les fonts. Tenim **10 minuts**. El guió dura uns 9 min 20 s i les diapositives 14 i 15 estan ocultes per a preguntes.

**Falta completar** el grup, l’ID de Kaggle, la universitat, el grau i el correu de cada membre a la portada, i els responsables de cada fase a la diapositiva 3.

## Què defensem

- **Tarifa 3** és la primera opció. Va obtenir menys error en els 20 plecs de validació. L’RMSE mitjà va ser de 128,76 €, davant dels 135,24 € de v26 compacta.
- **v26 compacta** va obtenir el millor RMSE públic dels dos, 177,89417 € davant de 181,67811 €. La classificació privada encara és desconeguda.
- La diapositiva 7 compara deu models amb RMSE, MAE, P95 de l’error absolut i R². La 11 explica el biaix en viatges cars. La 13 mostra com vam utilitzar la IA amb l’exemple de Ridge. Si canvieu xifres, reviseu també el registre i les notes.

## Com compartir canvis

1. Aviseu el grup abans d’editar el PowerPoint. Git no combina automàticament dues versions del fitxer.
2. Si teniu una còpia anterior a la reescriptura de l’historial, conserveu-la i cloneu la branca actual en una carpeta nova.

   ```bash
   git clone --branch defensa-etr https://github.com/claraarriazu/mineria-dades-project.git mineria-defensa
   cd mineria-defensa
   ```

3. Si ja sou a la branca `defensa-etr`, feu `git pull --ff-only` abans d’editar. Deseu el PowerPoint i exporteu també el PDF amb els dos annexos. Reviseu el resultat en mode presentació.
4. Des de l’arrel del repositori, pugeu els dos fitxers junts.

   ```bash
   git add presentation/Defensa_ETR.pptx presentation/Defensa_ETR.pdf
   git commit -m "docs: actualitza la defensa ETR"
   git push origin defensa-etr
   ```

Si algú ja ha pujat una versió nova, guardeu la vostra còpia i coordineu els canvis amb el grup. Eviteu forçar el `push`. Mantingueu les dades i les prediccions fora de Git.

# Defensa ETR · 17 de desembre

[PowerPoint editable](Defensa_ETR.pptx) · [PDF per revisar](Defensa_ETR.pdf) · [Resultats i configuracions](Registre_ETR.md)

Editeu **Defensa_ETR.pptx** amb PowerPoint. Les notes de cada diapositiva inclouen el guió, el temps i les fonts. Tenim **10 minuts**. El guió dura uns 9 min 20 s i les diapositives 14 i 15 estan ocultes per a preguntes.

La portada recull les dades del grup 6. La diapositiva 3 atribueix les fases 1–3 a tot l’equip i les fases 4–6 a la Laia Noguer. Mantingueu aquesta informació coherent amb el guió.

Consulteu la [guia de reproducció](../README.md#reproducció) i el [mapa de la diapositiva 7](../README.md#mapa-de-la-diapositiva-7). Els enllaços de les diapositives 8 i 9 apunten a cada recepta a `main`. Si moveu fitxers, reviseu també les notes i els enllaços del PDF.

La carpeta [preparacio/](preparacio/) conté material d’estudi intern de l’equip, que no forma part del lliurament: el [guió final](preparacio/Guion_Final.docx), el [guió anterior](preparacio/Guion_Defensa.docx) i la [guia dels models](preparacio/Guia_Models_Defensa.docx).

## Què defensem

- **Tarifa 3** és la primera opció. Va obtenir menys error en els 20 plecs de validació. L’RMSE mitjà va ser de 128,76 €, davant dels 135,24 € de v26 compacta.
- **v26 compacta** va obtenir el millor RMSE públic dels dos, 177,89417 € davant de 181,67811 €. La classificació privada encara és desconeguda.
- La diapositiva 7 compara deu models amb RMSE, MAE, P95 de l’error absolut i R². La 11 explica el biaix en viatges cars. La 13 mostra com vam utilitzar la IA amb l’exemple de Ridge. Si canvieu xifres, reviseu també el registre i les notes.

## Com compartir canvis

1. Aviseu el grup abans d’editar el PowerPoint. Git no combina automàticament dues versions del fitxer.
2. Si teniu una còpia anterior a la reescriptura de l’historial, conserveu-la i cloneu la branca actual en una carpeta nova.

   ```bash
   git clone --branch main https://github.com/claraarriazu/mineria-dades-project.git mineria-defensa
   cd mineria-defensa
   ```

3. Si ja sou a la branca `main`, feu `git pull --ff-only` abans d’editar. Deseu el PowerPoint i exporteu també el PDF amb els dos annexos. Reviseu el resultat en mode presentació.
4. Des de l’arrel del repositori, pugeu els dos fitxers junts.

   ```bash
   git add presentation/Defensa_ETR.pptx presentation/Defensa_ETR.pdf
   git commit -m "docs: actualitza la defensa ETR"
   git push origin main
   ```

Si algú ja ha pujat una versió nova, guardeu la vostra còpia i coordineu els canvis amb el grup. Eviteu forçar el `push`. Mantingueu les dades i les prediccions fora de Git.

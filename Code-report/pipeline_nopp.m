%% =========================================================================
%% PIPELINE COMPLET V5 — 96 COMBINAISONS (sans permutations)
%% 16 rehausseurs × 6 seuillages = 96 combinaisons
%% =========================================================================
%%
%% Pour chaque combinaison (Ri × Si) :
%%   Grid search paramètres seuillage → F1 vs GT
%%   → Meilleure combinaison globale retenue
%%
%%
%% Rehausseurs (16) :
%%   R1  Frangi brut         R2  Frangi^0.5
%%   R3  Gabor               R4  DDFB
%%   R5  DoG                 R6  Hessien MS
%%   R7  F×(1+G)             R8  F×(1+G)×(1+DoG)
%%   R9  F×(1+G+D)           R10 0.4F+0.3G+0.2D+0.1DoG
%%   R11 F×(1+G+D)×(1+H)     R12 Fsqrt×(1+G)
%%   R13 Fsqrt×(1+G)×(1+DoG) R14 Fsqrt×(1+G+D)
%%   R15 0.4Fsqrt+0.3G+...   R16 Fsqrt×(1+G+D)×(1+H)
%%
%% Seuillages (6) avec grid search paramètres :
%%   S1 Otsu (aucun param)
%%   S2 Percentile : p ∈ [80,82,84,85,86,87,88,89,90]
%%   S3 Sauvola    : window ∈ [15,25,35,51] × k ∈ [0.1,0.2,0.3,0.5]
%%   S4 GMM        : n_init ∈ [3,5,8]
%%   S5 Hysteresis grille 12×12 (score proxy local)
%%   S6 Hysteresis fixe : Tlow ∈ [0.05,0.10,0.15,0.20]
%%                        × Thigh ∈ [0.20,0.25,0.30,0.35,0.40]
%%
%% Dossiers attendus :
%%   images_CLAM/    images prétraitées
%%   mask/           masques FOV DRIVE
%%   1st_manual/     ground truth DRIVE
%% =========================================================================

clear; clc; close all;

%% =========================================================================
%% DOSSIERS
%% =========================================================================
inputFolder = 'images_CLAM/';
maskFolder  = 'mask/';
gtFolder    = '1st_manual/';

%% =========================================================================
%% PARAMÈTRES FIXES
%% =========================================================================
tophat_r  = 5;
se_tophat = strel('disk', tophat_r);

frangi_p.ScaleRange=[1 4]; frangi_p.ScaleRatio=0.5;
frangi_p.BetaOne=0.3; frangi_p.BetaTwo=1.5; frangi_p.BlackWhite=false;

gabor_p.wavelength=5; gabor_p.sigma=2.5;
gabor_p.gamma=0.25; gabor_p.orientations=0:30:150;

ddfb_p.orientations=0:20:160; ddfb_p.scales=[1.5,2.5,3.5]; ddfb_p.len=7;
dog_p.sigma1=1.0; dog_p.sigma2=2.5;
hess_p.scales=1:0.5:4; hess_p.alpha=0.5; hess_p.beta=0.5; hess_p.gamma=15;

morpho_r = 1;

%% =========================================================================
%% GRILLES
%% =========================================================================

%% Seuillage
pct_grid       = [80,82,84,85,86,87,88,89,90];
sauv_win_grid  = [15,25,35,51];
sauv_k_grid    = [0.1,0.2,0.3,0.5];
gmm_init_grid  = [3,5,8];
hyst_low_grid  = [0.05,0.10,0.15,0.20];
hyst_high_grid = [0.20,0.25,0.30,0.35,0.40];
hyst_lv        = linspace(0.02,0.20,12);   % grille 12×12 pour S5
hyst_hv        = linspace(0.10,0.50,12);

%% =========================================================================
%% NOMS
%% =========================================================================
rehaus_noms = {'R1  Frangi brut','R2  Frangi^0.5','R3  Gabor','R4  DDFB','R5  DoG','R6  Hessien MS','R7  F×(1+G)','R8  F×(1+G)×(1+DoG)','R9  F×(1+G+D)','R10 0.4F+0.3G+0.2D+0.1DoG','R11 F×(1+G+D)×(1+H)','R12 Fsqrt×(1+G)','R13 Fsqrt×(1+G)×(1+DoG)','R14 Fsqrt×(1+G+D)','R15 0.4Fsqrt+0.3G+0.2D+0.1DoG','R16 Fsqrt×(1+G+D)×(1+H)'};
seuil_noms = {'S1 Otsu','S2 Percentile','S3 Sauvola','S4 GMM','S5 Hyst grille','S6 Hyst fixe'};

N_R = numel(rehaus_noms);
N_S = numel(seuil_noms);
se_h = conndef(2,'minimal');

%% =========================================================================
%% PRÉCALCUL NOYAUX
%% =========================================================================
gabor_kernels = precalc_gabor(gabor_p);
ddfb_kernels  = precalc_ddfb(ddfb_p);

%% =========================================================================
%% CHARGEMENT ET PRÉCALCUL REHAUSSEMENTS
%% =========================================================================
extensions = {'*.png','*.jpg','*.bmp','*.tif'};
files = [];
for e = extensions
    files = [files; dir(fullfile(inputFolder, e{1}))];
end
if isempty(files), error('Aucune image trouvée dans %s', inputFolder); end
fprintf('Images trouvées : %d\n\n', numel(files));

F_all=cell(numel(files),1); Fs_all=cell(numel(files),1);
G_all=cell(numel(files),1); D_all=cell(numel(files),1);
DoG_all=cell(numel(files),1); H_all=cell(numel(files),1);
mask_all=cell(numel(files),1); gt_all=cell(numel(files),1);
valid_idx=[];

fprintf('--- Précalcul rehaussements ---\n');
for i = 1:numel(files)
    [~,nom_base,~] = fileparts(files(i).name);
    nom_original   = regexprep(nom_base,'_CLAM$','');

    img_raw = imread(fullfile(inputFolder,files(i).name));
    if size(img_raw,3)==3, img_raw=img_raw(:,:,1); end
    img_d = double(img_raw)/255.0;

    mask = load_mask(maskFolder,nom_original);
    if isempty(mask), continue; end
    if ~isequal(size(mask),size(img_d)), mask=imresize(mask,size(img_d),'nearest'); end

    gt = load_gt(gtFolder,nom_original);
    if isempty(gt), continue; end
    if ~isequal(size(gt),size(img_d)), gt=imresize(gt,size(img_d),'nearest'); end

    img_inv=1-img_d; img_inv(~mask)=0;
    img_th=imtophat(img_inv,se_tophat); img_th(~mask)=0;

    F=compute_frangi(img_th,frangi_p); F=normalize_mask(F,mask); F(~mask)=0;
    Fs=F.^0.5; Fs=normalize_mask(Fs,mask); Fs(~mask)=0;
    G=compute_gabor(img_th,mask,gabor_kernels); G=normalize_mask(G,mask); G(~mask)=0;
    D=compute_ddfb(img_th,mask,ddfb_kernels); D=normalize_mask(D,mask); D(~mask)=0;
    DoG=compute_dog(img_th,mask,dog_p); DoG=normalize_mask(DoG,mask); DoG(~mask)=0;
    H=compute_hessian_ms(img_th,mask,hess_p); H=normalize_mask(H,mask); H(~mask)=0;

    F_all{i}=F; Fs_all{i}=Fs; G_all{i}=G;
    D_all{i}=D; DoG_all{i}=DoG; H_all{i}=H;
    mask_all{i}=mask; gt_all{i}=gt;
    valid_idx(end+1)=i;
    fprintf('  [%d/%d] %s\n',i,numel(files),files(i).name);
end
fprintf('\n');

N_valid = numel(valid_idx);

%% =========================================================================
%% EXPLORATION — 96 COMBINAISONS (F1 vs GT)
%% =========================================================================
fprintf('=== EXPLORATION : %d × %d = %d combinaisons ===\n\n', N_R, N_S, N_R*N_S);

best_f1_global = -Inf;
best_ri=1; best_si=1;
best_seg_params = struct();
f1_table = zeros(N_R, N_S);

for ri = 1:N_R
    fprintf('--- Rehausseur : %s ---\n', rehaus_noms{ri});
    drawnow('update');

    %% Carte rehaussement pour toutes les images
    enh_all = cell(numel(files),1);
    for ii = 1:N_valid
        i = valid_idx(ii);
        enh_all{i} = compute_rehaus(ri, F_all{i}, Fs_all{i}, G_all{i}, ...
                                    D_all{i}, DoG_all{i}, H_all{i}, mask_all{i});
    end

    for si = 1:N_S

        %% Grid search seuillage → meilleure seg de base
        [seg_base_best, best_seuil_p] = gridsearch_seuillage(...
            si, enh_all, mask_all, gt_all, valid_idx, ...
            pct_grid, sauv_win_grid, sauv_k_grid, gmm_init_grid, ...
            hyst_low_grid, hyst_high_grid, hyst_lv, hyst_hv, ...
            morpho_r, se_h);

        %% Évaluation directe — F1 sur segmentation brute (sans post-traitement)
        best_f1_rs = mean_f1_segs(seg_base_best, mask_all, gt_all, valid_idx);
        best_pp    = struct('bord',0,'area',0,'recon',0,'L',0,'erode',0);

        f1_table(ri,si) = best_f1_rs;

        %% Afficher nom seuillage + F1 + paramètres retenus
        sp = best_seuil_p;
        param_str = '';
        switch si
            case 1,  param_str = '';
            case 2,  param_str = sprintf('  [p=%d]', sp.p);
            case 3,  param_str = sprintf('  [window=%d k=%.2f]', sp.win, sp.k);
            case 4,  param_str = sprintf('  [n_init=%d]', sp.n);
            case 5,  param_str = sprintf('  [Tlow=%.2f Thigh=%.2f]', sp.tl, sp.th);
            case 6,  param_str = sprintf('  [Tlow=%.2f Thigh=%.2f]', sp.tl, sp.th);
        end
        fprintf('  %-18s : F1=%.4f%s\n', seuil_noms{si}, best_f1_rs, param_str);
        fprintf('  [DEBUG] si=%d seuil_noms{si}=%s\n', si, seuil_noms{si});
        pause(0.01);

        if best_f1_rs > best_f1_global
            best_f1_global = best_f1_rs;
            best_ri = ri; best_si = si;
            best_seg_params.seuil    = best_seuil_p;
            best_seg_params.postproc = best_pp;
        end
    end
    fprintf('\n');
end

%% =========================================================================
%% RÉSUMÉ OPTIMISATION
%% =========================================================================
fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════════════════╗\n');
fprintf('║         RÉSULTAT OPTIMISATION — 96 COMBINAISONS                    ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Rehausseur  : %-53s║\n', rehaus_noms{best_ri});
fprintf('║  Seuillage   : %-53s║\n', seuil_noms{best_si});
fprintf('║  F1 optimal  : %-53.4f║\n', best_f1_global);
fprintf('╠══════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Post-trait. : AUCUN — F1 calculé sur segmentation brute           ║\n');
fprintf('╚══════════════════════════════════════════════════════════════════════╝\n\n');

%% Tableau F1
fprintf('╔══════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║         TABLEAU F1 — 16 rehausseurs × 6 seuillages                         ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('║ %-28s │  S1     S2     S3     S4     S5     S6   ║\n','Rehausseur');
fprintf('╠══════════════════════════════════════════════════════════════════════════════╣\n');
for ri2=1:N_R
    if ri2==7
        fprintf('╠══════════════════════════════════════════════════════════════════════════════╣\n');
    end
    fprintf('║ %-28s │ ',rehaus_noms{ri2});
    for si2=1:N_S
        mark=' '; if ri2==best_ri&&si2==best_si, mark='★'; end
        fprintf('%.3f%s ',f1_table(ri2,si2),mark);
    end
    fprintf('║\n');
end
fprintf('╚══════════════════════════════════════════════════════════════════════════════╝\n\n');

%% Top 10
[f1_flat,idx_flat]=sort(f1_table(:),'descend');
[ri_flat,si_flat]=ind2sub([N_R,N_S],idx_flat);
fprintf('TOP 10 COMBINAISONS :\n');
fprintf('%-3s │ %-32s │ %-22s │ F1\n','Rg','Rehausseur','Seuillage');
fprintf('%s\n',repmat('-',75,1));
for k=1:min(10,numel(f1_flat))
    mark='  '; if k==1, mark='★ '; end
    fprintf('%s%-2d │ %-32s │ %-22s │ %.4f\n',...
        mark,k,rehaus_noms{ri_flat(k)},seuil_noms{si_flat(k)},f1_flat(k));
end
fprintf('\n');

%% =========================================================================
%% ÉVALUATION FINALE
%% =========================================================================
fprintf('=== ÉVALUATION FINALE ===\n\n');

enh_final = cell(numel(files),1);
for ii = 1:N_valid
    i = valid_idx(ii);
    enh_final{i} = compute_rehaus(best_ri, F_all{i}, Fs_all{i}, G_all{i}, ...
                                   D_all{i}, DoG_all{i}, H_all{i}, mask_all{i});
end

seg_base_final = apply_best_seuillage(best_si, enh_final, mask_all, valid_idx, ...
    best_seg_params.seuil, morpho_r, se_h);

metrics_all = zeros(N_valid,6);
for ii = 1:N_valid
    i   = valid_idx(ii);
    seg = seg_base_final{i};   %% segmentation brute — sans post-traitement
    [f1,se,sp,pre,dice,acc] = compute_metrics(seg,mask_all{i},gt_all{i});
    metrics_all(ii,:) = [f1,se,sp,pre,dice,acc];
    [~,nom_base,~] = fileparts(files(valid_idx(ii)).name);
    fprintf('  [%s]  F1=%.4f  Se=%.4f  Sp=%.4f  Dice=%.4f\n',...
        nom_base,f1,se,sp,dice);
end

m = mean(metrics_all,1);
s = std(metrics_all,0,1);

fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════════════════╗\n');
fprintf('║              RÉSUMÉ FINAL — PIPELINE COMPLET V5                    ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Rehausseur  : %-53s║\n', rehaus_noms{best_ri});
fprintf('║  Seuillage   : %-53s║\n', seuil_noms{best_si});
fprintf('║  Post-trait. : AUCUN — segmentation brute                           ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Métrique    │  Moyenne  │  Écart-type                             ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  F1          │  %.4f   │  %.4f                                   ║\n', m(1),s(1));
fprintf('║  Sensibilité │  %.4f   │  %.4f                                   ║\n', m(2),s(2));
fprintf('║  Spécificité │  %.4f   │  %.4f                                   ║\n', m(3),s(3));
fprintf('║  Précision   │  %.4f   │  %.4f                                   ║\n', m(4),s(4));
fprintf('║  Dice        │  %.4f   │  %.4f                                   ║\n', m(5),s(5));
fprintf('║  Accuracy    │  %.4f   │  %.4f                                   ║\n', m(6),s(6));
fprintf('╚══════════════════════════════════════════════════════════════════════╝\n\n');
fprintf('Traitement terminé sur %d image(s).\n', N_valid);

%% =========================================================================
%% FIGURE 1 — HEATMAP F1 : 16 rehausseurs × 6 seuillages
%% Affichée après l'exploration des 96 combinaisons
%% Montre le F1 de chaque combinaison — meilleure cellule encadrée en vert
%% =========================================================================
fig1 = figure('Name','Fig.1 — Heatmap F1 : 16 rehausseurs × 6 seuillages',...
    'Color',[0.07 0.07 0.10],'Units','normalized','Position',[0.02 0.08 0.96 0.85]);

ax_hm = axes(fig1);
imagesc(ax_hm, f1_table);
colormap(ax_hm, hot);
cb = colorbar(ax_hm);
cb.Color = 'w'; cb.Label.String = 'Score F1 (après post-traitement optimisé)';
cb.Label.Color = 'w'; cb.Label.FontSize = 9;
clim(ax_hm, [0 max(f1_table(:))*1.05]);

set(ax_hm,'Color',[0.12 0.12 0.18],'XColor','w','YColor','w',...
    'XTick',1:N_S,'XTickLabel',seuil_noms,...
    'YTick',1:N_R,'YTickLabel',rehaus_noms,...
    'FontSize',8,'TickLabelInterpreter','none',...
    'GridColor',[1 1 1 0.3],'XGrid','on','YGrid','on',...
    'GridLineStyle',':','LineWidth',0.5);
xtickangle(ax_hm, 20);

%% Valeurs dans chaque cellule
for ri2=1:N_R
    for si2=1:N_S
        val = f1_table(ri2,si2);
        clr = 'w'; if val > 0.55, clr='k'; end
        text(si2, ri2, sprintf('%.3f',val),...
            'Color',clr,'HorizontalAlignment','center',...
            'VerticalAlignment','middle','FontSize',7,'FontWeight','bold',...
            'Parent',ax_hm);
    end
end

%% Encadrer la meilleure cellule en vert
hold(ax_hm,'on');
rectangle(ax_hm,'Position',[best_si-0.5 best_ri-0.5 1 1],...
    'EdgeColor',[0.2 1 0.4],'LineWidth',3);
plot(ax_hm, best_si, best_ri, 'p','MarkerSize',16,...
    'MarkerFaceColor',[0.2 1 0.4],'MarkerEdgeColor','k');

%% Ligne de séparation rehausseurs individuels / fusions
hold(ax_hm,'on');
yline(ax_hm,6.5,'--','Color',[0.7 0.7 0.7],'LineWidth',1.5,...
    'Label','← Individuels | Fusions →','LabelColor','w','FontSize',8);

title(ax_hm,...
    {sprintf('{\\bf Heatmap F1 — 16 rehausseurs × 6 seuillages (V5, %d combinaisons)}', N_R*N_S),...
    sprintf('Meilleure combinaison : %s × %s → F1=%.4f (encadrée vert)',...
    rehaus_noms{best_ri}, seuil_noms{best_si}, best_f1_global)},...
    'Color','w','FontSize',11,'FontWeight','bold');
xlabel(ax_hm,'Méthode de seuillage','Color','w','FontSize',10,'FontWeight','bold');
ylabel(ax_hm,'Rehausseur vasculaire','Color','w','FontSize',10,'FontWeight','bold');

annotation(fig1,'textbox',[0.01 0.01 0.98 0.025],...
    'String',sprintf(['Chaque cellule = F1 moyen sur 20 images après grid search seuillage  |  '...
    'Couleur : noir=faible → rouge → jaune=fort  |  '...
    'Sans post-traitement — F1 évalué directement sur segmentation brute']),...
    'Color',[0.7 0.9 1],'BackgroundColor',[0.10 0.10 0.18],...
    'EdgeColor',[0.4 0.5 0.7],'FontSize',8,...
    'HorizontalAlignment','center','VerticalAlignment','middle');

%% =========================================================================
%% FIGURE 2 — PIPELINE PAR ÉTAPE sur la meilleure image (8 panneaux)
%% Affichée après l'évaluation finale
%% Montre chaque transformation appliquée à la meilleure image
%% =========================================================================

%% Identifier la meilleure image
[~, best_img_ii] = max(metrics_all(:,1));
best_img_i = valid_idx(best_img_ii);
[~,nom_best,~] = fileparts(files(best_img_i).name);

%% Recalculer les étapes pour la meilleure image
img_raw_fig = imread(fullfile(inputFolder,files(best_img_i).name));
if size(img_raw_fig,3)==3, img_raw_fig=img_raw_fig(:,:,1); end
img_d_fig = double(img_raw_fig)/255.0;
mask_fig  = mask_all{best_img_i};
gt_fig    = gt_all{best_img_i};

img_inv_fig = 1-img_d_fig; img_inv_fig(~mask_fig)=0;
img_th_fig  = imtophat(img_inv_fig,se_tophat); img_th_fig(~mask_fig)=0;

enh_fig = enh_final{best_img_i};
seg_brut_fig = seg_base_final{best_img_i};   %% segmentation brute — sans post-traitement

[f1_fig,se_fig,sp_fig,pre_fig,dice_fig,~] = compute_metrics(seg_brut_fig,mask_fig,gt_fig);

%% Préparer overlays
ig = mat2gray(img_d_fig); ig(~mask_fig)=0;
rgb_base = repmat(ig,[1 1 3]);

%% Overlay segmentation brute — vert (segmentation finale = brute ici)
sb = double(seg_brut_fig & mask_fig);
ov_brut = rgb_base;
ov_brut(:,:,1) = min(1, ig.*(1-0.7*sb) + 0.15*sb);
ov_brut(:,:,2) = min(1, ig.*(1-0.7*sb) + 0.95*sb);
ov_brut(:,:,3) = min(1, ig.*(1-0.7*sb) + 0.25*sb);
ov_brut(repmat(~mask_fig,[1 1 3]))=0;

%% Overlay TP/FP/FN
TP_d = double(seg_brut_fig & gt_fig & mask_fig);
FP_d = double(seg_brut_fig & ~gt_fig & mask_fig);
FN_d = double(~seg_brut_fig & gt_fig & mask_fig);
ov_err = rgb_base;
ov_err(:,:,1) = min(1, ig.*(1-0.7*(TP_d+FP_d+FN_d)) + 0.9*FP_d);
ov_err(:,:,2) = min(1, ig.*(1-0.7*(TP_d+FP_d+FN_d)) + 0.9*TP_d);
ov_err(:,:,3) = min(1, ig.*(1-0.7*(TP_d+FP_d+FN_d)) + 0.9*FN_d);
ov_err(repmat(~mask_fig,[1 1 3]))=0;

%% GT image
gt_rgb = repmat(double(gt_fig & mask_fig),[1 1 3]);

%% Figure 2
fig2 = figure('Name',sprintf('Fig.2 — Pipeline par étape : %s (F1=%.4f)',nom_best,f1_fig),...
    'Color',[0.07 0.07 0.10],'Units','normalized','Position',[0.01 0.05 0.98 0.90]);

%% Panel 1 : Image CLAM (entrée du pipeline)
ax2_1=subplot(2,4,1);
imshow(ig,'Parent',ax2_1);
title({'{\bf1. Image CLAM}','Entrée : CLAHE + médian + correction illumination'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel('Canal vert normalisé [0,1] dans le masque FOV','Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_1,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 2 : Top Hat
ax2_2=subplot(2,4,2);
th_disp=mat2gray(img_th_fig); th_disp(~mask_fig)=0;
imshow(th_disp,'Parent',ax2_2);
title({'{\bf2. White Top Hat (r=5px)}','Rehaussement des structures fines claires'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel('Vaisseaux détachés du fond — structures > 5px supprimées','Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_2,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 3 : Carte rehausseur optimal (colormap hot)
ax2_3=subplot(2,4,3);
enh_disp=enh_fig; enh_disp(~mask_fig)=0;
imshow(enh_disp,'Parent',ax2_3);
colormap(ax2_3,hot);
cb2=colorbar(ax2_3); cb2.Color='w';
cb2.Label.String='Réponse normalisée'; cb2.Label.Color='w'; cb2.Label.FontSize=7;
title({sprintf('{\\bf3. Carte rehausseur %s}',rehaus_noms{best_ri}),...
    'Fusion Frangi × Gabor × DDFB normalisée'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel('Rouge/jaune = forte probabilité de vaisseau','Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_3,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 4 : Segmentation brute (= segmentation finale, sans post-traitement)
ax2_4=subplot(2,4,4);
imshow(ov_brut,'Parent',ax2_4);
sp_label = best_seg_params.seuil;
if isfield(sp_label,'p'),   param_str=sprintf('p=%d',sp_label.p);
elseif isfield(sp_label,'win'), param_str=sprintf('w=%d k=%.2f',sp_label.win,sp_label.k);
elseif isfield(sp_label,'n'),   param_str=sprintf('n=%d reg=%.0e',sp_label.n,sp_label.reg);
elseif isfield(sp_label,'tl'),  param_str=sprintf('Tl=%.2f Th=%.2f',sp_label.tl,sp_label.th);
else, param_str='auto'; end
title({sprintf('{\\bf4. Segmentation (vert)}'),sprintf('%s — %s',seuil_noms{best_si},param_str)},...
    'Color',[0.4 1 0.5],'FontSize',8,'FontWeight','bold');
xlabel(sprintf('F1=%.4f  Se=%.4f  Sp=%.4f  Pré=%.4f',f1_fig,se_fig,sp_fig,pre_fig),...
    'Color',[0.4 1 0.5],'FontSize',7,'FontWeight','bold');
set(ax2_4,'XColor',[0.2 0.8 0.4],'YColor',[0.2 0.8 0.4],'LineWidth',1.5,'Box','on');

%% Panel 5 : Masque FOV (anciennement post-traitement — supprimé)
ax2_5=subplot(2,4,5);
mask_rgb = repmat(double(mask_fig),[1 1 3]);
imshow(mask_rgb,'Parent',ax2_5);
title({'{\bf5. Masque FOV (Field of View)}','Zone d''évaluation : pixels intra-rétiniens uniquement'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel(sprintf('%.1f%% de pixels actifs sur %d×%d px',...
    100*nnz(mask_fig)/numel(mask_fig), size(mask_fig,1), size(mask_fig,2)),...
    'Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_5,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 6 : Ground Truth
ax2_6=subplot(2,4,6);
imshow(gt_rgb,'Parent',ax2_6);
title({'{\bf6. Ground Truth}','Annotation manuelle expert (DRIVE dataset)'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel('Référence gold standard pour le calcul des métriques','Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_6,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 7 : TP/FP/FN
ax2_7=subplot(2,4,7);
imshow(ov_err,'Parent',ax2_7);
title({'{\bf7. Analyse erreurs : TP / FP / FN}','Vert=vrais positifs  Rouge=faux positifs  Bleu=manqués'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel(sprintf('TP=%d  FP=%d  FN=%d  → Dice=%.4f',...
    sum(TP_d(:)>0.5), sum(FP_d(:)>0.5), sum(FN_d(:)>0.5), dice_fig),...
    'Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_7,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

%% Panel 8 : Masque FOV
ax2_8=subplot(2,4,8);
mask_rgb = repmat(double(mask_fig),[1 1 3]);
imshow(mask_rgb,'Parent',ax2_8);
title({'{\bf8. Masque FOV (Field of View)}','Zone d''évaluation : pixels intra-rétiniens uniquement'},...
    'Color','w','FontSize',8,'FontWeight','bold');
xlabel(sprintf('%.1f%% de pixels actifs sur %d×%d px',...
    100*nnz(mask_fig)/numel(mask_fig), size(mask_fig,1), size(mask_fig,2)),...
    'Color',[0.7 0.7 0.7],'FontSize',7);
set(ax2_8,'XColor',[0.3 0.3 0.4],'YColor',[0.3 0.3 0.4],'Box','on');

annotation(fig2,'textbox',[0.01 0.01 0.98 0.025],...
    'String',sprintf(['Image : %s (F1 max sur 20 images)  |  Pipeline V5 optimal : '...
    '%s → %s — Sans post-traitement  |  '...
    'F1=%.4f  Se=%.4f  Sp=%.4f  Pré=%.4f  Dice=%.4f'],...
    nom_best, rehaus_noms{best_ri}, seuil_noms{best_si},...
    f1_fig, se_fig, sp_fig, pre_fig, dice_fig),...
    'Color',[0.7 0.9 1],'BackgroundColor',[0.10 0.10 0.18],...
    'EdgeColor',[0.4 0.5 0.7],'FontSize',8,...
    'HorizontalAlignment','center','VerticalAlignment','middle');

%% =========================================================================
%% FIGURE 3 — MÉTRIQUES FINALES (3 panneaux)
%% Affichée après l'évaluation finale
%% Résumé quantitatif des performances sur les 20 images
%% =========================================================================
fig3 = figure('Name','Fig.3 — Métriques finales pipeline V5',...
    'Color',[0.07 0.07 0.10],'Units','normalized','Position',[0.03 0.08 0.94 0.80]);

%% Panel 1 : Barres des 6 métriques moyennes avec écart-types
ax3_1=subplot(1,3,1);
metric_noms_long = {'F1','Sensibilité','Spécificité','Précision','Dice','Accuracy'};
bar_clr=[1.00 0.85 0.10;0.30 0.90 0.50;0.30 0.60 0.90;...
         0.90 0.40 0.40;0.80 0.50 0.90;0.50 0.80 0.90];
hold(ax3_1,'on');
for k=1:6
    b=bar(ax3_1,k,m(k)); b.FaceColor=bar_clr(k,:); b.EdgeColor='none'; b.BarWidth=0.65;
end
errorbar(ax3_1,1:6,m,s,'k.','LineWidth',1.5,'CapSize',8);
set(ax3_1,'Color',[0.12 0.12 0.18],'XColor','w','YColor','w',...
    'XTick',1:6,'XTickLabel',{'F1','Se','Sp','Pré','Dice','Acc'},...
    'FontSize',9,'GridColor',[1 1 1 0.12]);
ylabel(ax3_1,'Score moyen ± écart-type (20 images)','Color','w','FontSize',9);
xlabel(ax3_1,'Métrique d''évaluation','Color','w','FontSize',9);
title(ax3_1,{'{\bf Métriques finales — Pipeline V5 optimal}','Moyennes sur 20 images DRIVE training'},...
    'Color','w','FontSize',10,'FontWeight','bold');
ylim(ax3_1,[0 1.10]); grid(ax3_1,'on'); box(ax3_1,'off');
for k=1:6
    text(k, m(k)+s(k)+0.03, sprintf('%.4f\n±%.4f',m(k),s(k)),...
        'Color','w','HorizontalAlignment','center','FontSize',7,...
        'Parent',ax3_1);
end

%% Panel 2 : F1/Se/Dice par image
ax3_2=subplot(1,3,2);
hold(ax3_2,'on');
x_img = 1:N_valid;
noms_court = arrayfun(@(k) sprintf('%d',21+k-1), 1:N_valid, 'UniformOutput',false);
plot(ax3_2,x_img,metrics_all(:,1),'o-','Color',[1 0.85 0.1],'LineWidth',1.8,...
    'MarkerSize',6,'DisplayName',sprintf('F1 (moy=%.4f)',m(1)));
plot(ax3_2,x_img,metrics_all(:,2),'s-','Color',[0.30 0.90 0.50],'LineWidth',1.8,...
    'MarkerSize',6,'DisplayName',sprintf('Sensibilité (moy=%.4f)',m(2)));
plot(ax3_2,x_img,metrics_all(:,5),'d-','Color',[0.80 0.50 0.90],'LineWidth',1.8,...
    'MarkerSize',6,'DisplayName',sprintf('Dice (moy=%.4f)',m(5)));
yline(ax3_2,m(1),'--','Color',[1 0.85 0.1],'LineWidth',1.2,...
    'Label',sprintf('F1 moy=%.4f',m(1)),'LabelColor','w','FontSize',7);
yline(ax3_2,m(2),'--','Color',[0.30 0.90 0.50],'LineWidth',1.2,...
    'Label',sprintf('Se moy=%.4f',m(2)),'LabelColor','w','FontSize',7);
yline(ax3_2,m(5),'--','Color',[0.80 0.50 0.90],'LineWidth',1.2,...
    'Label',sprintf('Dice moy=%.4f',m(5)),'LabelColor','w','FontSize',7);
legend(ax3_2,'TextColor','w','Color',[0.12 0.12 0.2],'EdgeColor','none',...
    'FontSize',8,'Location','south');
set(ax3_2,'Color',[0.12 0.12 0.18],'XColor','w','YColor','w',...
    'XTick',x_img,'XTickLabel',noms_court,'XTickLabelRotation',45,...
    'FontSize',8,'GridColor',[1 1 1 0.12]);
xlabel(ax3_2,'Numéro image DRIVE (training)','Color','w','FontSize',9);
ylabel(ax3_2,'Score','Color','w','FontSize',9);
title(ax3_2,{'{\bf F1 / Sensibilité / Dice par image}','Variabilité inter-image sur DRIVE training'},...
    'Color','w','FontSize',10,'FontWeight','bold');
ylim(ax3_2,[0 1]); grid(ax3_2,'on'); box(ax3_2,'off');

%% Panel 3 : Meilleur F1 par rehausseur
ax3_3=subplot(1,3,3);
f1_per_rehaus = max(f1_table,[],2);
hold(ax3_3,'on');
for ri2=1:N_R
    col_r=[0.30 0.60 0.90]; if ri2==best_ri, col_r=[1 0.85 0.1]; end
    b=bar(ax3_3,ri2,f1_per_rehaus(ri2));
    b.FaceColor=col_r; b.EdgeColor='none'; b.BarWidth=0.7;
end
xline(ax3_3,6.5,'--','Color',[0.6 0.6 0.6],'LineWidth',1.5,...
    'Label','Individuels | Fusions','LabelColor','w','FontSize',8);
set(ax3_3,'Color',[0.12 0.12 0.18],'XColor','w','YColor','w',...
    'XTick',1:N_R,...
    'XTickLabel',{'R1','R2','R3','R4','R5','R6','R7','R8',...
    'R9','R10','R11','R12','R13','R14','R15','R16'},...
    'XTickLabelRotation',45,'FontSize',8,'GridColor',[1 1 1 0.12]);
ylabel(ax3_3,'Meilleur F1 (tous seuillages)','Color','w','FontSize',9);
xlabel(ax3_3,'Rehausseur vasculaire','Color','w','FontSize',9);
title(ax3_3,{'{\bf Meilleur F1 par rehausseur}',sprintf('Optimal : %s (jaune)',rehaus_noms{best_ri})},...
    'Color','w','FontSize',10,'FontWeight','bold');
ylim(ax3_3,[0 max(f1_per_rehaus)*1.18+0.01]); grid(ax3_3,'on'); box(ax3_3,'off');
for ri2=1:N_R
    text(ri2, f1_per_rehaus(ri2)+max(f1_per_rehaus)*0.025,...
        sprintf('%.3f',f1_per_rehaus(ri2)),'Color','w',...
        'HorizontalAlignment','center','FontSize',7,'FontWeight','bold',...
        'Parent',ax3_3);
end
legend(ax3_3,{'Autre rehausseur','Rehausseur optimal (★)'},...
    'TextColor','w','Color',[0.12 0.12 0.2],'EdgeColor','none',...
    'FontSize',8,'Location','north');

annotation(fig3,'textbox',[0.01 0.01 0.98 0.025],...
    'String',sprintf(['Pipeline V5 sans post-traitement — Meilleur pipeline : %s × %s  |  '...
    'F1 moyen=%.4f ± %.4f  Se=%.4f  Sp=%.4f  Pré=%.4f  Dice=%.4f'],...
    rehaus_noms{best_ri}, seuil_noms{best_si},...
    m(1),s(1),m(2),m(3),m(4),m(5)),...
    'Color',[0.7 0.9 1],'BackgroundColor',[0.10 0.10 0.18],...
    'EdgeColor',[0.4 0.5 0.7],'FontSize',8,...
    'HorizontalAlignment','center','VerticalAlignment','middle');

fprintf('Traitement terminé sur %d image(s).\n', N_valid);

%% =========================================================================
%% FONCTIONS LOCALES
%% =========================================================================

function [seg_base_best, best_params] = gridsearch_seuillage(...
    si, enh_all, mask_all, gt_all, valid_idx, ...
    pct_grid, sauv_win_grid, sauv_k_grid, gmm_init_grid, ...
    hyst_low_grid, hyst_high_grid, hyst_lv, hyst_hv, morpho_r, se_h)

    best_f1 = -Inf;
    seg_base_best = cell(size(enh_all));

    switch si
        case 1  %% Otsu — aucun paramètre
            best_params = struct('type',1);
            segs = apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                88,51,0.5,8,0.10,0.25,morpho_r,se_h,hyst_lv,hyst_hv);
            seg_base_best=segs;

        case 2  %% Percentile — grid search p
            best_params = struct('type',2,'p',pct_grid(1));
            for p=pct_grid
                segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                    p,51,0.5,8,0.10,0.25,morpho_r,se_h,hyst_lv,hyst_hv);
                f1=mean_f1_segs(segs,mask_all,gt_all,valid_idx);
                if f1>best_f1
                    best_f1=f1; best_params.p=p; seg_base_best=segs;
                end
            end

        case 3  %% Sauvola — grid search window × k
            best_params = struct('type',3,'win',sauv_win_grid(1),'k',sauv_k_grid(1));
            for w=sauv_win_grid
                for k=sauv_k_grid
                    segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                        88,w,k,8,0.10,0.25,morpho_r,se_h,hyst_lv,hyst_hv);
                    f1=mean_f1_segs(segs,mask_all,gt_all,valid_idx);
                    if f1>best_f1
                        best_f1=f1; best_params.win=w; best_params.k=k;
                        seg_base_best=segs;
                    end
                end
            end

        case 4  %% GMM — grid search n_init
            best_params = struct('type',4,'n',gmm_init_grid(1));
            for n=gmm_init_grid
                segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                    88,51,0.5,n,0.10,0.25,morpho_r,se_h,hyst_lv,hyst_hv);
                f1=mean_f1_segs(segs,mask_all,gt_all,valid_idx);
                if f1>best_f1
                    best_f1=f1; best_params.n=n; seg_base_best=segs;
                end
            end

        case 5  %% Hysteresis grille 12×12 — grid search par F1 vs GT
            best_params = struct('type',5,'tl',hyst_lv(1),'th',hyst_hv(end));
            for li=1:numel(hyst_lv)
                for hi=1:numel(hyst_hv)
                    if hyst_lv(li)>=hyst_hv(hi), continue; end
                    segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                        88,51,0.5,8,hyst_lv(li),hyst_hv(hi),morpho_r,se_h,hyst_lv,hyst_hv);
                    f1=mean_f1_segs(segs,mask_all,gt_all,valid_idx);
                    if f1>best_f1
                        best_f1=f1; best_params.tl=hyst_lv(li); best_params.th=hyst_hv(hi);
                        seg_base_best=segs;
                    end
                end
            end

        case 6  %% Hysteresis fixe — grid search Tlow × Thigh
            best_params = struct('type',6,'tl',hyst_low_grid(1),'th',hyst_high_grid(end));
            for tl=hyst_low_grid
                for th=hyst_high_grid
                    if tl>=th, continue; end
                    segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
                        88,51,0.5,8,tl,th,morpho_r,se_h,hyst_lv,hyst_hv);
                    f1=mean_f1_segs(segs,mask_all,gt_all,valid_idx);
                    if f1>best_f1
                        best_f1=f1; best_params.tl=tl; best_params.th=th;
                        seg_base_best=segs;
                    end
                end
            end
    end
end

function segs = apply_seuillage_batch(si, enh_all, mask_all, valid_idx, ...
    p, win, k, n_init, tl, th, mr, se_h, hlv, hhv)
    segs = cell(size(enh_all));
    for ii=1:numel(valid_idx)
        i=valid_idx(ii);
        segs{i}=apply_seuillage_one(si,enh_all{i},mask_all{i},...
            p,win,k,n_init,tl,th,mr,se_h,hlv,hhv);
    end
end

function seg = apply_seuillage_one(si,enh,mask,p,win,k,n_init,tl,th,mr,se_h,hlv,hhv)
    pv=enh(mask);
    switch si
        case 1
            t=graythresh(pv); seg=seg_thresh(enh,mask,t,mr);
        case 2
            t=prctile(pv,p); seg=seg_thresh(enh,mask,t,mr);
        case 3
            seg=sauvola_seg(enh,mask,win,k,mr);
        case 4
            seg=gmm_seg(enh,mask,n_init,mr);
        case 5
            seg=hyst_seg(enh,mask,tl,th,se_h,mr);
        case 6
            seg=hyst_seg(enh,mask,tl,th,se_h,mr);
    end
end

function segs = apply_best_seuillage(si, enh_all, mask_all, valid_idx, params, mr, se_h)
    hlv=linspace(0.02,0.20,12); hhv=linspace(0.10,0.50,12);
    p=88; win=51; k=0.5; n=8; tl=0.10; th=0.25;
    if isfield(params,'p'),   p=params.p; end
    if isfield(params,'win'), win=params.win; end
    if isfield(params,'k'),   k=params.k; end
    if isfield(params,'n'),   n=params.n; end
    if isfield(params,'tl'),  tl=params.tl; end
    if isfield(params,'th'),  th=params.th; end
    segs=apply_seuillage_batch(si,enh_all,mask_all,valid_idx,...
        p,win,k,n,tl,th,mr,se_h,hlv,hhv);
end

function f1 = mean_f1_segs(segs, mask_all, gt_all, valid_idx)
    vals=zeros(numel(valid_idx),1);
    for ii=1:numel(valid_idx)
        i=valid_idx(ii);
        [f,~,~,~,~,~]=compute_metrics(segs{i},mask_all{i},gt_all{i});
        vals(ii)=f;
    end
    f1=mean(vals);
end

function [best_f1, best_pp] = gridsearch_postproc(...
    seg_base, mask_all, gt_all, valid_idx, ...
    ordre, grid_bord, grid_area, grid_recon, grid_close_L, grid_erode)

    best_f1=-Inf;
    best_pp=struct('bord',0,'area',0,'recon',1,'L',3,'erode',0);

    for bv=grid_bord
        sc=eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,bv,0,1,3,0);
        if sc>best_f1, best_f1=sc; best_pp.bord=bv; end
    end
    for av=grid_area
        sc=eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,best_pp.bord,av,1,3,0);
        if sc>best_f1, best_f1=sc; best_pp.area=av; end
    end
    for rv=grid_recon
        sc=eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,...
            best_pp.bord,best_pp.area,rv,3,0);
        if sc>best_f1, best_f1=sc; best_pp.recon=rv; end
    end
    for lv=grid_close_L
        sc=eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,...
            best_pp.bord,best_pp.area,best_pp.recon,lv,0);
        if sc>best_f1, best_f1=sc; best_pp.L=lv; end
    end
    for ev=grid_erode
        sc=eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,...
            best_pp.bord,best_pp.area,best_pp.recon,best_pp.L,ev);
        if sc>best_f1, best_f1=sc; best_pp.erode=ev; end
    end
end

function sc = eval_postproc(seg_base,mask_all,gt_all,valid_idx,ordre,bord,area,recon,L,erode)
    vals=zeros(numel(valid_idx),1);
    for ii=1:numel(valid_idx)
        i=valid_idx(ii);
        seg=apply_postproc(seg_base{i},mask_all{i},ordre,bord,area,recon,L,erode);
        [f,~,~,~,~,~]=compute_metrics(seg,mask_all{i},gt_all{i});
        vals(ii)=f;
    end
    sc=mean(vals);
end

function seg = apply_postproc(seg, mask, ordre, bord, area, recon, L, erode)
    if bord>0
        bande=mask&~imerode(mask,strel('disk',bord));
        lbl=bwlabel(seg);
        for cc=1:max(lbl(:))
            px=(lbl==cc);
            if nnz(px)>0&&(nnz(px&bande)/nnz(px))>0.50, seg(px)=false; end
        end
        seg(~mask)=false;
    end
    for step=1:4
        switch ordre(step)
            case 1
                if area>0, seg=bwareaopen(seg,area); seg(~mask)=false; end
            case 2
                seg=imfill(seg,'holes'); seg(~mask)=false;
            case 3
                marker=imerode(seg,strel('disk',recon));
                seg=logical(imreconstruct(marker,seg)); seg(~mask)=false;
            case 4
                seg_c=seg;
                for theta=0:30:150
                    sc2=imclose(seg,strel('line',L,theta)); sc2(~mask)=false;
                    zone=imdilate(seg,strel('disk',2));
                    seg_c=seg_c|(sc2&zone);
                end
                seg=seg_c; seg(~mask)=false;
        end
    end
    if erode>0
        seg=seg&imerode(mask,strel('disk',erode));
    else
        seg=seg&mask;
    end
end

function [f1,se,sp,pre,dice,acc]=compute_metrics(seg,mask,gt)
    if isempty(seg), f1=0;se=0;sp=0;pre=0;dice=0;acc=0; return; end
    sm=seg(mask); gm=gt(mask);
    TP=sum(sm&gm); FP=sum(sm&~gm); FN=sum(~sm&gm); TN=sum(~sm&~gm);
    se=TP/(TP+FN+eps); sp=TN/(TN+FP+eps); pre=TP/(TP+FP+eps);
    f1=2*pre*se/(pre+se+eps); dice=2*TP/(2*TP+FP+FN+eps);
    acc=(TP+TN)/(TP+TN+FP+FN+eps);
end

function seg=seg_thresh(enh,mask,t,r)
    seg=false(size(enh)); seg(mask)=enh(mask)>=t;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg=hyst_seg(img,mask,tl,th,se_h,r)
    strong=(img>=th)&mask; weak=(img>=tl)&mask&~strong; seg=strong;
    for iter=1:100
        nd=imdilate(seg,se_h); ns=seg|(nd&weak);
        if isequal(ns,seg), break; end; seg=ns;
    end
    seg(~mask)=false;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg=sauvola_seg(img,mask,win_size,k,r)
    R=0.5; half=floor(win_size/2);
    ip=padarray(img,[half half],'symmetric');
    lm=imboxfilt(ip,win_size); lq=imboxfilt(ip.^2,win_size);
    lm=lm(half+1:end-half,half+1:end-half);
    lq=lq(half+1:end-half,half+1:end-half);
    ls=sqrt(max(0,lq-lm.^2));
    thresh=lm.*(1+k*(ls/R-1));
    seg=false(size(img)); seg(mask)=img(mask)>=thresh(mask);
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg=gmm_seg(img,mask,n_init,r)
    pixels=double(img(mask)); best_thresh=prctile(pixels,88); best_ll=Inf;
    rng(42);
    for t=1:n_init
        try
            gm=fitgmdist(pixels,2,'Start','randSample','Replicates',1,...
                'RegularizationValue',1e-5,...
                'Options',statset('MaxIter',200,'TolFun',1e-6));
            if gm.NegativeLogLikelihood<best_ll
                best_ll=gm.NegativeLogLikelihood;
                [mu_s,idx_s]=sort(gm.mu);
                mu1=mu_s(1); mu2=mu_s(2);
                s1=sqrt(gm.Sigma(1,1,idx_s(1))); s2=sqrt(gm.Sigma(1,1,idx_s(2)));
                a=1/(2*s2^2)-1/(2*s1^2); b_c=mu1/s1^2-mu2/s2^2;
                cv=mu2^2/(2*s2^2)-mu1^2/(2*s1^2)+log(s1/s2);
                if abs(a)<eps, best_thresh=(mu1+mu2)/2;
                else
                    disc=b_c^2-4*a*cv;
                    if disc<0, best_thresh=(mu1+mu2)/2;
                    else
                        rv=[(-b_c+sqrt(disc))/(2*a),(-b_c-sqrt(disc))/(2*a)];
                        vv=rv(rv>mu1&rv<mu2);
                        if isempty(vv), best_thresh=(mu1+mu2)/2;
                        else, best_thresh=vv(1); end
                    end
                end
            end
        catch, best_thresh=prctile(pixels,88); end
    end
    seg=false(size(img)); seg(mask)=img(mask)>=best_thresh;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function enh=compute_rehaus(ri,F,Fs,G,D,DoG,H,mask)
    switch ri
        case 1,  raw=F;
        case 2,  raw=Fs;
        case 3,  raw=G;
        case 4,  raw=D;
        case 5,  raw=DoG;
        case 6,  raw=H;
        case 7,  raw=F.*(1+G);
        case 8,  raw=F.*(1+G).*(1+DoG);
        case 9,  raw=F.*(1+G+D);
        case 10, raw=0.4*F+0.3*G+0.2*D+0.1*DoG;
        case 11, raw=F.*(1+G+D).*(1+H);
        case 12, raw=Fs.*(1+G);
        case 13, raw=Fs.*(1+G).*(1+DoG);
        case 14, raw=Fs.*(1+G+D);
        case 15, raw=0.4*Fs+0.3*G+0.2*D+0.1*DoG;
        case 16, raw=Fs.*(1+G+D).*(1+H);
    end
    enh=normalize_mask(raw,mask); enh(~mask)=0;
end

function out=normalize_mask(img,mask)
    out=double(img); v=out(mask); mn=min(v); mx=max(v);
    if mx-mn<eps, out(:)=0; return; end
    out=(out-mn)/(mx-mn); out=max(0,min(1,out)); out(~mask)=0;
end

function mask=load_mask(maskFolder,nom)
    mask=[];
    exts={'.gif','.png','.bmp','.tif','.jpg'};
    for e=exts
        c=dir(fullfile(maskFolder,[nom,e{1}]));
        if ~isempty(c)
            m=imread(fullfile(maskFolder,c(1).name));
            if size(m,3)==3, m=rgb2gray(m); end
            mask=m>0; return;
        end
    end
    for e=exts
        c=dir(fullfile(maskFolder,[nom,'_mask',e{1}]));
        if ~isempty(c)
            m=imread(fullfile(maskFolder,c(1).name));
            if size(m,3)==3, m=rgb2gray(m); end
            mask=m>0; return;
        end
    end
    num_str=regexp(nom,'^\d+','match');
    if ~isempty(num_str)
        for e=exts
            c=dir(fullfile(maskFolder,[num_str{1},'_training_mask',e{1}]));
            if ~isempty(c)
                m=imread(fullfile(maskFolder,c(1).name));
                if size(m,3)==3, m=rgb2gray(m); end
                mask=m>0; return;
            end
        end
        all_f=dir(fullfile(maskFolder,'*.gif'));
        for k=1:numel(all_f)
            if contains(all_f(k).name,num_str{1})
                m=imread(fullfile(maskFolder,all_f(k).name));
                if size(m,3)==3, m=rgb2gray(m); end
                mask=m>0; return;
            end
        end
    end
end

function gt=load_gt(gtFolder,nom)
    gt=[];
    exts={'.gif','.png','.bmp','.tif','.jpg'};
    for e=exts
        c=dir(fullfile(gtFolder,[nom,e{1}]));
        if ~isempty(c)
            g=imread(fullfile(gtFolder,c(1).name));
            if size(g,3)==3, g=rgb2gray(g); end
            gt=g>0; return;
        end
    end
    num_str=regexp(nom,'^\d+','match');
    if ~isempty(num_str)
        c=dir(fullfile(gtFolder,[num_str{1},'_manual1.*']));
        if ~isempty(c)
            g=imread(fullfile(gtFolder,c(1).name));
            if size(g,3)==3, g=rgb2gray(g); end
            gt=g>0; return;
        end
    end
end

function kernels=precalc_gabor(p)
    n=numel(p.orientations); kernels=cell(n,1);
    sx=p.sigma; sy=p.sigma/p.gamma;
    for k=1:n
        theta=deg2rad(p.orientations(k));
        [xg,yg]=meshgrid(-ceil(3*sx):ceil(3*sx),-ceil(3*sy):ceil(3*sy));
        xt=xg*cos(theta)+yg*sin(theta); yt=-xg*sin(theta)+yg*cos(theta);
        g=exp(-0.5*(xt.^2/sx^2+yt.^2/sy^2)).*cos(2*pi*xt/p.wavelength);
        g=g-mean(g(:)); g=g/(sum(abs(g(:)))+eps); kernels{k}=g;
    end
end

function kernels=precalc_ddfb(p)
    nO=numel(p.orientations); nS=numel(p.scales); kernels=cell(nO,nS);
    for oi=1:nO
        theta=deg2rad(p.orientations(oi));
        for sc=1:nS
            s=p.scales(sc); L=round(p.len*s); W=max(1,round(s));
            sz=2*max(L,W)+1;
            [xg,yg]=meshgrid(-floor(sz/2):floor(sz/2),-floor(sz/2):floor(sz/2));
            xr=xg*cos(theta)+yg*sin(theta); yr=-xg*sin(theta)+yg*cos(theta);
            inner=(abs(xr)<=L)&(abs(yr)<=W); outer=(abs(xr)<=L)&(abs(yr)<=2*W)&~inner;
            kb=zeros(sz,sz);
            kb(inner)=1/max(1,nnz(inner)); kb(outer)=-0.5/max(1,nnz(outer));
            kb=kb-mean(kb(:)); kernels{oi,sc}=kb;
        end
    end
end

function F=compute_frangi(img,p)
    sigmas=p.ScaleRange(1):p.ScaleRatio:p.ScaleRange(2);
    beta=2*p.BetaOne^2; c_val=2*p.BetaTwo^2;
    [r,col]=size(img); AF=zeros(r,col,numel(sigmas));
    for s=1:numel(sigmas)
        sig=sigmas(s); ksz=2*ceil(3*sig)+1; xv=-floor(ksz/2):floor(ksz/2);
        [X,Y]=meshgrid(xv,xv);
        Gk=exp(-(X.^2+Y.^2)/(2*sig^2)); Gk=Gk/sum(Gk(:));
        Gxx=(X.^2/sig^4-1/sig^2).*Gk; Gxy=(X.*Y/sig^4).*Gk;
        Gyy=(Y.^2/sig^4-1/sig^2).*Gk;
        Dxx=sig^2*conv2(double(img),Gxx,'same');
        Dxy=sig^2*conv2(double(img),Gxy,'same');
        Dyy=sig^2*conv2(double(img),Gyy,'same');
        tmp=sqrt((Dxx-Dyy).^2+4*Dxy.^2);
        L1=0.5*(Dxx+Dyy+tmp); L2=0.5*(Dxx+Dyy-tmp);
        L2(abs(L2)<eps)=eps;
        Rb=(L1./L2).^2; S2=L1.^2+L2.^2;
        If=exp(-Rb/beta).*(1-exp(-S2/c_val));
        if p.BlackWhite, If(L2<0)=0; else, If(L2>0)=0; end
        AF(:,:,s)=If;
    end
    F=mat2gray(max(AF,[],3));
end

function G=compute_gabor(img,mask,kernels)
    G=zeros(size(img));
    for k=1:numel(kernels), G=max(G,abs(conv2(img,kernels{k},'same'))); end
    G=mat2gray(G); G(~mask)=0;
end

function D=compute_ddfb(img,mask,kernels)
    [nO,nS]=size(kernels); resp=zeros(size(img));
    for oi=1:nO
        for sc=1:nS
            r=conv2(img,kernels{oi,sc},'same'); resp=max(resp,r);
        end
    end
    resp(resp<0)=0; resp(~mask)=0; D=mat2gray(resp); D(~mask)=0;
end

function DoG=compute_dog(img,mask,p)
    s1=p.sigma1; s2=p.sigma2; ksz=2*ceil(3*s2)+1;
    xv=-floor(ksz/2):floor(ksz/2); [X,Y]=meshgrid(xv,xv);
    G1=exp(-(X.^2+Y.^2)/(2*s1^2)); G1=G1/sum(G1(:));
    G2=exp(-(X.^2+Y.^2)/(2*s2^2)); G2=G2/sum(G2(:));
    dog=conv2(double(img),G1-G2,'same');
    dog(dog<0)=0; dog(~mask)=0; DoG=mat2gray(dog); DoG(~mask)=0;
end

function H=compute_hessian_ms(img,mask,p)
    sigmas=p.scales; [r,c]=size(img); H_all=zeros(r,c,numel(sigmas));
    for sc=1:numel(sigmas)
        sig=sigmas(sc); ksz=2*ceil(3*sig)+1; xv=-floor(ksz/2):floor(ksz/2);
        [X,Y]=meshgrid(xv,xv);
        Gk=exp(-(X.^2+Y.^2)/(2*sig^2)); Gk=Gk/sum(Gk(:));
        Gxx=sig^2*(X.^2/sig^4-1/sig^2).*Gk;
        Gxy=sig^2*(X.*Y/sig^4).*Gk;
        Gyy=sig^2*(Y.^2/sig^4-1/sig^2).*Gk;
        Dxx=conv2(double(img),Gxx,'same');
        Dxy=conv2(double(img),Gxy,'same');
        Dyy=conv2(double(img),Gyy,'same');
        tmp=sqrt((Dxx-Dyy).^2+4*Dxy.^2);
        L1=0.5*(Dxx+Dyy+tmp); L2=0.5*(Dxx+Dyy-tmp);
        valid=(L2<0); Ra2=(L1./(L2+eps)).^2; S2=L1.^2+L2.^2;
        Hf=exp(-Ra2/(2*p.alpha^2)).*(1-exp(-S2/(2*p.beta^2*p.gamma^2)));
        Hf(~valid)=0; Hf(Hf<0)=0; H_all(:,:,sc)=Hf;
    end
    H=mat2gray(max(H_all,[],3)); H(~mask)=0;
end
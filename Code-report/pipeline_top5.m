%% =========================================================================
%% TOP 5 REHAUSSEURS × P1 + P2
%% =========================================================================
%%
%% Teste les 5 meilleurs rehausseurs (issus de pipelinev5_nopp) avec
%% leur meilleur seuillage associé, puis applique P1 et P2.
%%
%% Combinaisons testées :
%%   R5  DoG          × S5 Hyst grille  (F1 brut = 0.6362)
%%   R6  Hessien MS   × S2 Percentile   (F1 brut = 0.6246)
%%   R1  Frangi       × S2 Percentile   (F1 brut = 0.6240)
%%   R2  Frangi√      × S2 Percentile   (F1 brut = 0.6240)
%%   R9  F×(1+G+D)    × S2 Percentile   (F1 brut = 0.6231)
%%
%% Post-traitements :
%%   P1 : bwareaopen → imrecon → fermeture linéaire
%%        grid search : bord×area×recon×L×erode par F1 vs GT
%%   P2 : bwareaopen → bwskel → imdilate(r)
%%        grid search : r ∈ [1,2,3,4,5] par F1 vs GT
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

frangi_p.ScaleRange  = [1 3]; frangi_p.ScaleRatio = 0.5;
frangi_p.BetaOne     = 0.3;   frangi_p.BetaTwo    = 1.5;
frangi_p.BlackWhite  = false;

gabor_p.wavelength   = 5;
gabor_p.sigma        = 2.5;
gabor_p.gamma        = 0.25;
gabor_p.orientations = 0:15:160;

ddfb_p.orientations  = 0:20:160;
ddfb_p.scales        = [1.5, 2.5, 3.5];
ddfb_p.len           = 7;

dog_p.sigma1  = 1.0;
dog_p.sigma2  = 2.5;

hess_p.scales = 1:0.5:4;
hess_p.alpha  = 0.5;
hess_p.beta   = 0.5;
hess_p.gamma  = 15;

morpho_r = 1;
se_h     = conndef(2,'minimal');

%% =========================================================================
%% GRILLES POST-TRAITEMENT P1
%% =========================================================================
grid_bord    = [0,3,5,7];
grid_area    = [0,5,10,30];
grid_recon   = [1];
grid_close_L = [3,5,7];
grid_erode   = [0,3,5,7];
ordre_P1     = [1 2 3];

skel_radii   = [1,2,3,4,5];

%% =========================================================================
%% TOP 5 COMBINAISONS À TESTER
%% =========================================================================
top5 = {
    'R5  DoG',         5, 'S5 Hyst grille', 5, 0.6362;
    'R6  Hessien MS',  6, 'S2 Percentile',  2, 0.6246;
    'R1  Frangi brut', 1, 'S2 Percentile',  2, 0.6240;
    'R2  Frangi^0.5',  2, 'S2 Percentile',  2, 0.6240;
    'R9  F×(1+G+D)',   9, 'S2 Percentile',  2, 0.6231
};

%% Paramètres seuillage pour chaque combinaison
%% (issus de pipelinev5_nopp)
seuil_params = {
    struct('type',5,'tl',0.04,'th',0.35);  %% R5 × Hyst grille
    struct('type',2,'p',84);               %% R6 × Percentile
    struct('type',2,'p',84);               %% R1 × Percentile
    struct('type',2,'p',84);               %% R2 × Percentile
    struct('type',2,'p',84);               %% R9 × Percentile
};

%% =========================================================================
%% PRÉCALCUL NOYAUX
%% =========================================================================
gabor_kernels = precalc_gabor(gabor_p);
ddfb_kernels  = precalc_ddfb(ddfb_p);

%% =========================================================================
%% CHARGEMENT IMAGES
%% =========================================================================
extensions = {'*.png','*.jpg','*.bmp','*.tif'};
files = [];
for e = extensions
    files = [files; dir(fullfile(inputFolder, e{1}))];
end
if isempty(files), error('Aucune image trouvée dans %s', inputFolder); end
fprintf('Images trouvées : %d\n\n', numel(files));

mask_all  = cell(numel(files),1);
gt_all    = cell(numel(files),1);
img_all   = cell(numel(files),1);
valid_idx = [];

%% Précalcul filtres de base
F_all   = cell(numel(files),1);
Fs_all  = cell(numel(files),1);
G_all   = cell(numel(files),1);
D_all   = cell(numel(files),1);
DoG_all = cell(numel(files),1);
H_all   = cell(numel(files),1);

fprintf('--- Précalcul filtres ---\n');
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

    img_inv = 1-img_d; img_inv(~mask)=0;
    img_th  = imtophat(img_inv,se_tophat); img_th(~mask)=0;

    F  = compute_frangi(img_th,frangi_p);
    F  = normalize_mask(F,mask);  F(~mask)=0;
    Fs = F.^0.5; Fs = normalize_mask(Fs,mask); Fs(~mask)=0;
    G  = compute_gabor(img_th,mask,gabor_kernels);
    G  = normalize_mask(G,mask);  G(~mask)=0;
    D  = compute_ddfb(img_th,mask,ddfb_kernels);
    D  = normalize_mask(D,mask);  D(~mask)=0;
    DoG = compute_dog(img_th,mask,dog_p);
    DoG = normalize_mask(DoG,mask); DoG(~mask)=0;
    H  = compute_hessian_ms(img_th,mask,hess_p);
    H  = normalize_mask(H,mask);  H(~mask)=0;

    F_all{i}=F; Fs_all{i}=Fs; G_all{i}=G;
    D_all{i}=D; DoG_all{i}=DoG; H_all{i}=H;
    mask_all{i}=mask; gt_all{i}=gt; img_all{i}=img_d;
    valid_idx(end+1)=i;
    fprintf('  [%d/%d] %s\n',i,numel(files),files(i).name);
end
fprintf('\n');

%% =========================================================================
%% EXPLORATION TOP 5
%% =========================================================================
fprintf('=== EXPLORATION TOP 5 REHAUSSEURS × P1 + P2 ===\n\n');

N_top = size(top5,1);
results = struct();
results.noms      = top5(:,1);
results.f1_brut   = cell2mat(top5(:,5));
results.f1_P1     = zeros(N_top,1);
results.f1_P2     = zeros(N_top,1);
results.pp_P1     = cell(N_top,1);
results.r_P2      = zeros(N_top,1);
results.metrics_P1 = cell(N_top,1);
results.metrics_P2 = cell(N_top,1);
results.seg_P1    = cell(N_top,numel(files));
results.seg_P2    = cell(N_top,numel(files));

for k = 1:N_top
    nom_rehaus = top5{k,1};
    ri         = top5{k,2};
    nom_seuil  = top5{k,3};
    si         = top5{k,4};
    f1_brut    = top5{k,5};
    sp         = seuil_params{k};

    fprintf('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');
    fprintf('  [%d/5] %s × %s  (F1 brut=%.4f)\n', k, nom_rehaus, nom_seuil, f1_brut);
    fprintf('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

    %% Calcul carte rehaussement
    enh_all = cell(numel(files),1);
    for ii = 1:numel(valid_idx)
        i = valid_idx(ii);
        enh_all{i} = compute_rehaus(ri, F_all{i}, Fs_all{i}, G_all{i}, ...
                                    D_all{i}, DoG_all{i}, H_all{i}, mask_all{i});
    end

    %% Application seuillage optimal retenu
    seg_base = cell(numel(files),1);
    for ii = 1:numel(valid_idx)
        i = valid_idx(ii);
        seg_base{i} = apply_seuillage(si, enh_all{i}, mask_all{i}, sp, morpho_r, se_h);
    end

    %% ── Grid search P1 ──────────────────────────────────────────────────
    fprintf('  Grid search P1 classique...\n');
    [f1_P1, pp] = gridsearch_P1(seg_base, mask_all, gt_all, valid_idx, ...
        ordre_P1, grid_bord, grid_area, grid_recon, grid_close_L, grid_erode);
    results.f1_P1(k) = f1_P1;
    results.pp_P1{k} = pp;
    fprintf('  P1 → F1=%.4f  [bord=%d area=%d recon=%d L=%d erode=%d]\n', ...
        f1_P1, pp.bord, pp.area, pp.recon, pp.L, pp.erode);

    %% Métriques P1 par image
    met_P1 = zeros(numel(valid_idx),6);
    for ii = 1:numel(valid_idx)
        i   = valid_idx(ii);
        seg = apply_P1(seg_base{i}, mask_all{i}, ordre_P1, pp);
        results.seg_P1{k,i} = seg;
        [f1,se,sp2,pre,dice,acc] = compute_metrics(seg,mask_all{i},gt_all{i});
        met_P1(ii,:) = [f1,se,sp2,pre,dice,acc];
    end
    results.metrics_P1{k} = met_P1;

    %% ── Grid search P2 ──────────────────────────────────────────────────
    fprintf('  Grid search P2 squelettisation...\n');
    best_f1_skel = -Inf; best_r = 1;
    for r = skel_radii
        vals = zeros(numel(valid_idx),1);
        for ii = 1:numel(valid_idx)
            i   = valid_idx(ii);
            seg = apply_P2(seg_base{i}, mask_all{i}, pp.bord, pp.area, r, pp.erode);
            [f1,~,~,~,~,~] = compute_metrics(seg,mask_all{i},gt_all{i});
            vals(ii) = f1;
        end
        f1_r = mean(vals);
        fprintf('    r=%d → F1=%.4f\n', r, f1_r);
        if f1_r > best_f1_skel
            best_f1_skel = f1_r;
            best_r = r;
        end
    end
    results.f1_P2(k)  = best_f1_skel;
    results.r_P2(k)   = best_r;
    fprintf('  P2 → F1=%.4f  [r=%d]\n\n', best_f1_skel, best_r);

    %% Métriques P2 par image
    met_P2 = zeros(numel(valid_idx),6);
    for ii = 1:numel(valid_idx)
        i   = valid_idx(ii);
        seg = apply_P2(seg_base{i}, mask_all{i}, pp.bord, pp.area, best_r, pp.erode);
        results.seg_P2{k,i} = seg;
        [f1,se,sp2,pre,dice,acc] = compute_metrics(seg,mask_all{i},gt_all{i});
        met_P2(ii,:) = [f1,se,sp2,pre,dice,acc];
    end
    results.metrics_P2{k} = met_P2;
end

%% =========================================================================
%% TABLEAU RÉCAPITULATIF
%% =========================================================================
fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║         TABLEAU RÉCAPITULATIF — TOP 5 × P1 vs P2                               ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  %-22s │ %-12s │ F1 brut │ F1 P1   │ F1 P2   │ Meilleur ║\n','Rehausseur','Seuillage');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════╣\n');

[best_f1_global, best_k] = max(max([results.f1_P1, results.f1_P2],[],2));
best_pipeline = 'P1';
if results.f1_P2(best_k) > results.f1_P1(best_k), best_pipeline = 'P2'; end

for k = 1:N_top
    f1b = results.f1_brut(k);
    f1P1 = results.f1_P1(k);
    f1P2 = results.f1_P2(k);
    best_str = 'P1';
    if f1P2 > f1P1, best_str = 'P2'; end
    mark = ' ';
    if k == best_k, mark = '★'; end
    fprintf('║%s %-22s │ %-12s │ %.4f  │ %.4f  │ %.4f  │ %-8s║\n',...
        mark, top5{k,1}, top5{k,3}, f1b, f1P1, f1P2, best_str);
end
fprintf('╠══════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Meilleur global : %s × %s → F1=%.4f%34s║\n',...
    top5{best_k,1}, best_pipeline, best_f1_global, '');
fprintf('╚══════════════════════════════════════════════════════════════════════════════════╝\n\n');

%% Tableau métriques détaillées
fprintf('╔══════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║         MÉTRIQUES DÉTAILLÉES — MEILLEUR PIPELINE POUR CHAQUE REHAUSSEUR        ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('║  %-22s │  F1±std        │  Se±std        │  Sp±std        ║\n','Rehausseur');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════╣\n');
for k = 1:N_top
    if results.f1_P1(k) >= results.f1_P2(k)
        m = mean(results.metrics_P1{k},1);
        s = std(results.metrics_P1{k},0,1);
        tag = 'P1';
    else
        m = mean(results.metrics_P2{k},1);
        s = std(results.metrics_P2{k},0,1);
        tag = sprintf('P2 r=%d',results.r_P2(k));
    end
    mark = ' '; if k==best_k, mark='★'; end
    fprintf('║%s %-22s │ %.4f±%.4f  │ %.4f±%.4f  │ %.4f±%.4f  ║\n',...
        mark, [top5{k,1},' (',tag,')'], m(1),s(1), m(2),s(2), m(3),s(3));
end
fprintf('╚══════════════════════════════════════════════════════════════════════════════════╝\n\n');

%% Sauvegarde
save('results_top5.mat','results','top5','seuil_params','valid_idx','files');
fprintf('Résultats sauvegardés dans results_top5.mat\n\n');

%% =========================================================================
%% FIGURES — Comparaison P1 vs P2 pour chaque rehausseur (meilleure image)
%% =========================================================================
fprintf('=== GÉNÉRATION FIGURES ===\n');

for k = 1:N_top
    met_P1 = results.metrics_P1{k};
    [~, best_ii] = max(met_P1(:,1));
    best_i = valid_idx(best_ii);
    [~,nom_base,~] = fileparts(files(best_i).name);

    img_d = img_all{best_i};
    mask  = mask_all{best_i};
    gt    = gt_all{best_i};
    seg_c = results.seg_P1{k,best_i};
    seg_s = results.seg_P2{k,best_i};

    [f1_c,se_c,sp_c,~,dice_c,~] = compute_metrics(seg_c,mask,gt);
    [f1_s,se_s,sp_s,~,dice_s,~] = compute_metrics(seg_s,mask,gt);

    TP_c=seg_c& gt; FP_c=seg_c&~gt; FN_c=~seg_c& gt;
    TP_s=seg_s& gt; FP_s=seg_s&~gt; FN_s=~seg_s& gt;

    ov_c = overlay_seg(img_d,seg_c,mask);
    ov_s = overlay_seg(img_d,seg_s,mask);

    fig = figure('Name',sprintf('[%d/5] %s — %s',k,top5{k,1},nom_base),...
        'Color',[0.08 0.08 0.12],'Units','normalized','Position',[0.01 0.02 0.98 0.90]);

    %% Ligne 1 : P1 Classique
    subplot(2,5,1); imshow(img_d.*double(mask));
    title('Image CLAM','Color','w','FontSize',8);

    subplot(2,5,2); imshow(uint8(seg_c&mask)*255);
    title('Seg. binaire P1','Color',[0.9 0.9 0.9],'FontSize',8);

    subplot(2,5,3); imshow(ov_c);
    title(sprintf('Overlay P1\nF1=%.4f Dice=%.4f',f1_c,dice_c),...
        'Color',[0.4 1 0.5],'FontSize',8);

    subplot(2,5,4);
    cmp=zeros(size(gt,1),size(gt,2),3);
    cmp(:,:,1)=double(FP_c); cmp(:,:,2)=double(TP_c); cmp(:,:,3)=double(FN_c);
    imshow(cmp);
    title('TP/FP/FN P1','Color','w','FontSize',8);
    xlabel('Vert=TP  Rouge=FP  Bleu=FN','Color',[0.6 0.6 0.6],'FontSize',7);

    subplot(2,5,5); imshow(gt);
    title('Ground Truth','Color','w','FontSize',8);

    %% Ligne 2 : P2 Squelettisation
    subplot(2,5,6); imshow(img_d.*double(mask));
    title('Image CLAM','Color','w','FontSize',8);

    subplot(2,5,7); imshow(uint8(seg_s&mask)*255);
    title(sprintf('Seg. binaire P2 r=%d',results.r_P2(k)),'Color',[0.9 0.9 0.9],'FontSize',8);

    subplot(2,5,8); imshow(ov_s);
    title(sprintf('Overlay P2\nF1=%.4f Dice=%.4f',f1_s,dice_s),...
        'Color',[0.4 0.8 1],'FontSize',8);

    subplot(2,5,9);
    cmp=zeros(size(gt,1),size(gt,2),3);
    cmp(:,:,1)=double(FP_s); cmp(:,:,2)=double(TP_s); cmp(:,:,3)=double(FN_s);
    imshow(cmp);
    title('TP/FP/FN P2','Color','w','FontSize',8);
    xlabel('Vert=TP  Rouge=FP  Bleu=FN','Color',[0.6 0.6 0.6],'FontSize',7);

    subplot(2,5,10); imshow(gt);
    title('Ground Truth','Color','w','FontSize',8);

    pp = results.pp_P1{k};
    sgtitle(sprintf('[%d/5] %s × %s — %s',k,top5{k,1},top5{k,3},nom_base),...
        'Color',[0.7 0.9 1],'FontSize',11,'FontWeight','bold');

    annotation(fig,'textbox',[0.01 0.002 0.98 0.048],...
        'String',sprintf('P1  F1=%.4f Se=%.4f Sp=%.4f  [bord=%d area=%d L=%d erode=%d]        |        P2(r=%d)  F1=%.4f Se=%.4f Sp=%.4f',...
        f1_c,se_c,sp_c,pp.bord,pp.area,pp.L,pp.erode,...
        results.r_P2(k),f1_s,se_s,sp_s),...
        'Color',[1 1 0.3],'BackgroundColor',[0.06 0.10 0.06],...
        'EdgeColor',[0.4 0.8 0.3],'FontSize',9,'FontWeight','bold',...
        'HorizontalAlignment','center','VerticalAlignment','middle');

    drawnow;
    fprintf('  Figure %d/5 — %s\n', k, top5{k,1});
end

fprintf('\nTraitement terminé.\n');

%% =========================================================================
%% FONCTIONS LOCALES
%% =========================================================================

function ov = overlay_seg(img_d, seg, mask)
    ov = repmat(img_d.*double(mask),[1 1 3]);
    s  = double(seg & mask);
    ov(:,:,1) = min(1, ov(:,:,1).*(1-0.7*s) + 0.15*s);
    ov(:,:,2) = min(1, ov(:,:,2).*(1-0.7*s) + 0.95*s);
    ov(:,:,3) = min(1, ov(:,:,3).*(1-0.7*s) + 0.25*s);
    ov(repmat(~mask,[1 1 3])) = 0;
end

function seg = apply_seuillage(si, enh, mask, sp, mr, se_h)
    switch si
        case 1  %% Otsu
            pv = enh(mask);
            t  = graythresh(pv);
            seg = seg_thresh(enh,mask,t,mr);
        case 2  %% Percentile
            pv = enh(mask);
            t  = prctile(pv,sp.p);
            seg = seg_thresh(enh,mask,t,mr);
        case 3  %% Sauvola
            seg = sauvola_seg(enh,mask,sp.win,sp.k,mr);
        case 4  %% GMM
            seg = gmm_seg(enh,mask,sp.n,sp.reg,mr);
        case 5  %% Hyst grille
            seg = hyst_seg(enh,mask,sp.tl,sp.th,se_h,mr);
        case 6  %% Hyst fixe
            seg = hyst_seg(enh,mask,sp.tl,sp.th,se_h,mr);
    end
end

function [best_f1, best_pp] = gridsearch_P1(seg_base, mask_all, gt_all, valid_idx, ...
    ordre, grid_bord, grid_area, grid_recon, grid_close_L, grid_erode)
    best_f1 = -Inf;
    best_pp = struct('bord',0,'area',0,'recon',1,'L',3,'erode',0);
    for bv = grid_bord
        sc = eval_P1(seg_base,mask_all,gt_all,valid_idx,ordre,bv,0,1,3,0);
        if sc > best_f1, best_f1=sc; best_pp.bord=bv; end
    end
    for av = grid_area
        sc = eval_P1(seg_base,mask_all,gt_all,valid_idx,ordre,best_pp.bord,av,1,3,0);
        if sc > best_f1, best_f1=sc; best_pp.area=av; end
    end
    for rv = grid_recon
        sc = eval_P1(seg_base,mask_all,gt_all,valid_idx,ordre,best_pp.bord,best_pp.area,rv,3,0);
        if sc > best_f1, best_f1=sc; best_pp.recon=rv; end
    end
    for lv = grid_close_L
        sc = eval_P1(seg_base,mask_all,gt_all,valid_idx,ordre,best_pp.bord,best_pp.area,best_pp.recon,lv,0);
        if sc > best_f1, best_f1=sc; best_pp.L=lv; end
    end
    for ev = grid_erode
        sc = eval_P1(seg_base,mask_all,gt_all,valid_idx,ordre,best_pp.bord,best_pp.area,best_pp.recon,best_pp.L,ev);
        if sc > best_f1, best_f1=sc; best_pp.erode=ev; end
    end
end

function sc = eval_P1(seg_base, mask_all, gt_all, valid_idx, ordre, bord, area, recon, L, erode)
    pp = struct('bord',bord,'area',area,'recon',recon,'L',L,'erode',erode);
    vals = zeros(numel(valid_idx),1);
    for ii = 1:numel(valid_idx)
        i   = valid_idx(ii);
        seg = apply_P1(seg_base{i},mask_all{i},ordre,pp);
        [f,~,~,~,~,~] = compute_metrics(seg,mask_all{i},gt_all{i});
        vals(ii) = f;
    end
    sc = mean(vals);
end

function seg = apply_P1(seg, mask, ordre, pp)
    bord=pp.bord; area=pp.area; recon=pp.recon; L=pp.L; erode=pp.erode;
    if bord > 0
        bande = mask & ~imerode(mask,strel('disk',bord));
        lbl = bwlabel(seg);
        for cc = 1:max(lbl(:))
            px = (lbl==cc);
            if nnz(px)>0 && (nnz(px&bande)/nnz(px))>0.50, seg(px)=false; end
        end
        seg(~mask) = false;
    end
    for step = 1:numel(ordre)
        switch ordre(step)
            case 1
                if area>0, seg=bwareaopen(seg,area); seg(~mask)=false; end
            case 2
                marker = imerode(seg,strel('disk',recon));
                seg = logical(imreconstruct(marker,seg)); seg(~mask)=false;
            case 3
                seg_c = seg;
                for theta = 0:30:150
                    sc2 = imclose(seg,strel('line',L,theta)); sc2(~mask)=false;
                    zone = imdilate(seg,strel('disk',2));
                    seg_c = seg_c | (sc2&zone);
                end
                seg = seg_c; seg(~mask)=false;
        end
    end
    if erode>0, seg=seg&imerode(mask,strel('disk',erode));
    else, seg=seg&mask; end
end

function seg = apply_P2(seg, mask, bord, area, skel_r, erode)
    if bord > 0
        bande = mask & ~imerode(mask,strel('disk',bord));
        lbl = bwlabel(seg);
        for cc = 1:max(lbl(:))
            px = (lbl==cc);
            if nnz(px)>0 && (nnz(px&bande)/nnz(px))>0.50, seg(px)=false; end
        end
        seg(~mask) = false;
    end
    if area > 0, seg=bwareaopen(seg,area); seg(~mask)=false; end
    skel = bwskel(seg);
    seg  = imdilate(skel,strel('disk',skel_r)); seg=seg&mask;
    if erode>0, seg=seg&imerode(mask,strel('disk',erode));
    else, seg=seg&mask; end
end

function [f1,se,sp,pre,dice,acc] = compute_metrics(seg,mask,gt)
    if isempty(seg), f1=0;se=0;sp=0;pre=0;dice=0;acc=0; return; end
    sm=seg(mask); gm=gt(mask);
    TP=sum(sm&gm); FP=sum(sm&~gm); FN=sum(~sm&gm); TN=sum(~sm&~gm);
    se=TP/(TP+FN+eps); sp=TN/(TN+FP+eps); pre=TP/(TP+FP+eps);
    f1=2*pre*se/(pre+se+eps); dice=2*TP/(2*TP+FP+FN+eps);
    acc=(TP+TN)/(TP+TN+FP+FN+eps);
end

function seg = seg_thresh(enh,mask,t,r)
    seg=false(size(enh)); seg(mask)=enh(mask)>=t;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg = hyst_seg(img,mask,tl,th,se_h,r)
    strong=(img>=th)&mask; weak=(img>=tl)&mask&~strong; seg=strong;
    for iter=1:100
        nd=imdilate(seg,se_h); ns=seg|(nd&weak);
        if isequal(ns,seg), break; end; seg=ns;
    end
    seg(~mask)=false;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg = sauvola_seg(img,mask,win_size,k,r)
    R=0.5; half=floor(win_size/2);
    ip=padarray(img,[half half],'symmetric');
    lm=imboxfilt(ip,win_size); lq=imboxfilt(ip.^2,win_size);
    lm=lm(half+1:end-half,half+1:end-half);
    lq=lq(half+1:end-half,half+1:end-half);
    ls=sqrt(max(0,lq-lm.^2));
    thresh=lm.*(1+k*(ls/0.5-1));
    seg=false(size(img)); seg(mask)=img(mask)>=thresh(mask);
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function seg = gmm_seg(img,mask,n_init,reg,r)
    pixels=double(img(mask)); best_thresh=prctile(pixels,88);
    try
        gm=fitgmdist(pixels,2,'Replicates',n_init,'RegularizationValue',reg,...
            'Options',statset('MaxIter',500,'TolFun',1e-7));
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
    catch, best_thresh=prctile(pixels,88); end
    seg=false(size(img)); seg(mask)=img(mask)>=best_thresh;
    seg=imopen(seg,strel('disk',r)); seg=imclose(seg,strel('disk',r));
    seg(~mask)=false;
end

function enh = compute_rehaus(ri,F,Fs,G,D,DoG,H,mask)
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
    enh = normalize_mask(raw,mask); enh(~mask)=0;
end

function out = normalize_mask(img,mask)
    out=double(img); v=out(mask); mn=min(v); mx=max(v);
    if mx-mn<eps, out(:)=0; return; end
    out=(out-mn)/(mx-mn); out=max(0,min(1,out)); out(~mask)=0;
end

function mask = load_mask(maskFolder,nom)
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
        for kk=1:numel(all_f)
            if contains(all_f(kk).name,num_str{1})
                m=imread(fullfile(maskFolder,all_f(kk).name));
                if size(m,3)==3, m=rgb2gray(m); end
                mask=m>0; return;
            end
        end
    end
end

function gt = load_gt(gtFolder,nom)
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

function kernels = precalc_gabor(p)
    n=numel(p.orientations); sx=p.sigma; sy=p.sigma/p.gamma;
    kernels=cell(n,1);
    for kk=1:n
        theta=deg2rad(p.orientations(kk));
        [xg,yg]=meshgrid(-ceil(3*sx):ceil(3*sx),-ceil(3*sy):ceil(3*sy));
        xt=xg*cos(theta)+yg*sin(theta); yt=-xg*sin(theta)+yg*cos(theta);
        g=exp(-0.5*(xt.^2/sx^2+yt.^2/sy^2)).*cos(2*pi*xt/p.wavelength);
        g=g-mean(g(:)); g=g/(sum(abs(g(:)))+eps); kernels{kk}=g;
    end
end

function kernels = precalc_ddfb(p)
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

function F = compute_frangi(img,p)
    sigmas=p.ScaleRange(1):p.ScaleRatio:p.ScaleRange(2);
    beta=2*p.BetaOne^2; c_val=2*p.BetaTwo^2;
    [r,col]=size(img); AF=zeros(r,col,numel(sigmas));
    for sc=1:numel(sigmas)
        sig=sigmas(sc); ksz=2*ceil(3*sig)+1; xv=-floor(ksz/2):floor(ksz/2);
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
        AF(:,:,sc)=If;
    end
    F=mat2gray(max(AF,[],3));
end

function G = compute_gabor(img,mask,kernels)
    G=zeros(size(img));
    for kk=1:numel(kernels), G=max(G,abs(conv2(img,kernels{kk},'same'))); end
    G=mat2gray(G); G(~mask)=0;
end

function D = compute_ddfb(img,mask,kernels)
    [nO,nS]=size(kernels); resp=zeros(size(img));
    for oi=1:nO
        for sc=1:nS
            r=conv2(img,kernels{oi,sc},'same'); resp=max(resp,r);
        end
    end
    resp(resp<0)=0; resp(~mask)=0; D=mat2gray(resp); D(~mask)=0;
end

function DoG = compute_dog(img,mask,p)
    s1=p.sigma1; s2=p.sigma2; ksz=2*ceil(3*s2)+1;
    xv=-floor(ksz/2):floor(ksz/2); [X,Y]=meshgrid(xv,xv);
    G1=exp(-(X.^2+Y.^2)/(2*s1^2)); G1=G1/sum(G1(:));
    G2=exp(-(X.^2+Y.^2)/(2*s2^2)); G2=G2/sum(G2(:));
    dog=conv2(double(img),G1-G2,'same');
    dog(dog<0)=0; dog(~mask)=0; DoG=mat2gray(dog); DoG(~mask)=0;
end

function H = compute_hessian_ms(img,mask,p)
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

%% =========================================================================
%% FIGURES IMAGE 36_training — Pipeline R1 × Percentile p=84 × P1
%% =========================================================================
%%
%% Génère les mêmes figures que pipeline_R1_v3.m pour la meilleure et pire
%% image, mais pour l'image 36_training spécifiquement.
%% Sauvegarde dans figures_R1/ (même dossier que pipeline_R1_v3.m).
%%
%% Étapes visualisées :
%%   1. Image CLAM
%%   2. Image inversée
%%   3. White Top Hat (r=5)
%%   4. Rehaussement Frangi (colormap hot)
%%   5. Seuillage brut (Percentile p=84)
%%   6. Segmentation P1
%%   7. Overlay segmentation P1 (vert)
%%   8. TP/FP/FN (vert=TP, rouge=FP, bleu=FN)
%%   9. Ground Truth
%%
%% Paramètres identiques à pipeline_R1_v3.m :
%%   Frangi : Scale[1,3], β₁=0.3, β₂=1.5, BlackWhite=false
%%   Top Hat : disque r=5px
%%   Seuillage : Percentile p=84
%%   P1 : bord=3, area=30, recon=1, L=5, erode=5
%%
%% Dossiers attendus :
%%   images_CLAM/    images prétraitées CLAHE→Médian→IllumCorr
%%   mask/           masques FOV DRIVE
%%   1st_manual/     ground truth DRIVE
%%   figures_R1/     dossier de sortie (créé si absent)
%% =========================================================================

clear; clc; close all;

%% =========================================================================
%% DOSSIERS
%% =========================================================================
inputFolder = 'images_CLAM/';
maskFolder  = 'mask/';
gtFolder    = '1st_manual/';
out_dir     = 'figures_R1';

if ~exist(out_dir,'dir'), mkdir(out_dir); end

%% =========================================================================
%% IMAGE CIBLE
%% =========================================================================
nom_cible = '36_training';
tag       = 'image36';

%% =========================================================================
%% PARAMÈTRES (identiques à pipeline_R1_v3.m)
%% =========================================================================
tophat_r  = 5;
se_tophat = strel('disk', tophat_r);

frangi_p.ScaleRange  = [1 3];
frangi_p.ScaleRatio  = 0.5;
frangi_p.BetaOne     = 0.3;
frangi_p.BetaTwo     = 1.5;
frangi_p.BlackWhite  = false;

morpho_r = 1;

%% Paramètres seuillage retenus
pct_best = 84;

%% Paramètres P1 retenus
pp.bord  = 3;
pp.area  = 30;
pp.recon = 1;
pp.L     = 5;
pp.erode = 5;
pp.ordre = [1 2 3];   % bwareaopen → imrecon → fermeture

%% =========================================================================
%% CHARGEMENT IMAGE CLAM
%% =========================================================================
fname_clam = fullfile(inputFolder, [nom_cible, '_CLAM.png']);
if ~exist(fname_clam, 'file')
    %% Essai sans suffixe _CLAM
    exts = {'.png','.jpg','.bmp','.tif'};
    found = false;
    for e = exts
        f = fullfile(inputFolder, [nom_cible, e{1}]);
        if exist(f,'file'), fname_clam = f; found = true; break; end
    end
    if ~found
        error('Image CLAM introuvable pour %s dans %s', nom_cible, inputFolder);
    end
end

img_raw = imread(fname_clam);
if size(img_raw,3) == 3, img_raw = img_raw(:,:,1); end
img_d = double(img_raw) / 255.0;
fprintf('Image chargée : %s\n', fname_clam);

%% =========================================================================
%% CHARGEMENT MASQUE
%% =========================================================================
mask = load_mask(maskFolder, nom_cible);
if isempty(mask)
    error('Masque introuvable pour %s', nom_cible);
end
if ~isequal(size(mask), size(img_d))
    mask = imresize(mask, size(img_d), 'nearest');
end
fprintf('Masque chargé (%.1f%% pixels valides)\n', 100*sum(mask(:))/numel(mask));

%% =========================================================================
%% CHARGEMENT GROUND TRUTH
%% =========================================================================
gt = load_gt(gtFolder, nom_cible);
if isempty(gt)
    error('Ground truth introuvable pour %s', nom_cible);
end
if ~isequal(size(gt), size(img_d))
    gt = imresize(gt, size(img_d), 'nearest');
end
fprintf('Ground truth chargé\n\n');

%% =========================================================================
%% PIPELINE R1 × PERCENTILE × P1
%% =========================================================================

%% Top Hat
img_inv = 1 - img_d;
img_inv(~mask) = 0;
img_th = imtophat(img_inv, se_tophat);
img_th(~mask) = 0;

%% Frangi (R1)
F   = compute_frangi(img_th, frangi_p);
enh = normalize_mask(F, mask);
enh(~mask) = 0;

%% Seuillage Percentile p=84
pv       = enh(mask);
t        = prctile(pv, pct_best);
seg_brut = false(size(enh));
seg_brut(mask) = enh(mask) >= t;
seg_brut = imopen(seg_brut, strel('disk', morpho_r));
seg_brut = imclose(seg_brut, strel('disk', morpho_r));
seg_brut(~mask) = false;

%% Post-traitement P1
seg_P1 = apply_postproc(seg_brut, mask, pp);

%% Métriques
[f1, se_m, sp_m, pre, ~, acc] = compute_metrics(seg_P1, mask, gt);
fprintf('=== Résultats image %s ===\n', nom_cible);
fprintf('F1=%.4f  Se=%.4f  Sp=%.4f  Pré=%.4f  Acc=%.4f\n\n', ...
    f1, se_m, sp_m, pre, acc);

%% =========================================================================
%% CONSTRUCTION DES OVERLAYS
%% =========================================================================

%% Overlay segmentation (vert)
ov_seg = overlay_seg(img_d, seg_P1, mask);

%% Carte TP/FP/FN
TP = seg_P1 &  gt & mask;
FP = seg_P1 & ~gt & mask;
FN = ~seg_P1 &  gt & mask;
cmp = zeros(size(gt,1), size(gt,2), 3);
cmp(:,:,1) = double(FP);   % rouge = FP
cmp(:,:,2) = double(TP);   % vert  = TP
cmp(:,:,3) = double(FN);   % bleu  = FN

%% =========================================================================
%% LISTE DES IMAGES À SAUVEGARDER
%% =========================================================================
imgs = {
    mat2gray(img_d .* double(mask)),           sprintf('%s_%s_01_CLAM.png',            tag, nom_cible);
    mat2gray(img_inv),                          sprintf('%s_%s_02_inverse.png',          tag, nom_cible);
    mat2gray(img_th),                           sprintf('%s_%s_03_tophat.png',           tag, nom_cible);
    mat2gray(enh),                              sprintf('%s_%s_04_rehaussement.png',     tag, nom_cible);
    repmat(mat2gray(double(seg_brut)),1,1,3),   sprintf('%s_%s_05_seuillage_brut.png',  tag, nom_cible);
    repmat(mat2gray(double(seg_P1)),1,1,3),     sprintf('%s_%s_06_seg_P1.png',          tag, nom_cible);
    ov_seg,                                     sprintf('%s_%s_07_overlay_P1.png',       tag, nom_cible);
    cmp,                                        sprintf('%s_%s_08_TPFPFN.png',           tag, nom_cible);
    repmat(mat2gray(double(gt)),1,1,3),         sprintf('%s_%s_09_ground_truth.png',    tag, nom_cible);
};

titres = {
    '1. Image CLAM',
    '2. Image inversée',
    '3. White Top Hat  r=5px',
    '4. Rehaussement Frangi  Scale[1,3]  β₁=0.3  β₂=1.5',
    sprintf('5. Seuillage brut  Percentile p=%d', pct_best),
    '6. Segmentation P1  (bord=3, area=30, recon=1, L=5, erode=5)',
    sprintf('7. Overlay P1   F1=%.4f  Se=%.4f  Sp=%.4f', f1, se_m, sp_m),
    '8. TP / FP / FN   (vert=TP  rouge=FP  bleu=FN)',
    '9. Ground Truth'
};

%% =========================================================================
%% SAUVEGARDE
%% =========================================================================
fprintf('Sauvegarde dans %s/ ...\n', out_dir);

for k = 1:size(imgs,1)
    img_k = imgs{k,1};
    fname = fullfile(out_dir, imgs{k,2});

    %% Image brute (sans axes ni titre) — pour rapport
    imwrite(im2uint8(img_k), fname);

    %% Image titrée — pour présentation
    fname_titled = strrep(fname, '.png', '_titled.png');
    fig_tmp = figure('Visible','off','Color',[0.08 0.08 0.12], ...
        'Units','pixels','Position',[0 0 600 520]);
    ax = axes(fig_tmp);
    if k == 4   %% Rehaussement en colormap hot
        imshow(img_k, 'Parent', ax);
        colormap(ax, hot);
    else
        imshow(img_k, 'Parent', ax);
    end
    title(ax, titres{k}, 'Color','w','FontSize',11,'FontWeight','bold');
    set(ax, 'XColor','none', 'YColor','none');
    xlabel(ax, sprintf('%s  —  %s', nom_cible, tag), ...
        'Color',[0.6 0.6 0.6], 'FontSize',9);
    exportgraphics(fig_tmp, fname_titled, 'Resolution',150);
    close(fig_tmp);

    fprintf('  [%d/9] %s\n', k, imgs{k,2});
end

fprintf('\nToutes les figures sauvegardées dans : %s/\n', out_dir);

%% =========================================================================
%% FONCTIONS LOCALES
%% =========================================================================

function seg = apply_postproc(seg, mask, pp)
    %% E0 : Suppression bord FOV
    if pp.bord > 0
        bande = mask & ~imerode(mask, strel('disk', pp.bord));
        lbl   = bwlabel(seg);
        for cc = 1:max(lbl(:))
            px = (lbl == cc);
            if nnz(px) > 0 && (nnz(px & bande) / nnz(px)) > 0.50
                seg(px) = false;
            end
        end
        seg(~mask) = false;
    end
    %% Étapes P1 dans l'ordre [1 2 3] = bwareaopen → imrecon → fermeture
    for step = 1:3
        switch pp.ordre(step)
            case 1  %% bwareaopen
                if pp.area > 0
                    seg = bwareaopen(seg, pp.area);
                    seg(~mask) = false;
                end
            case 2  %% imreconstruct
                if pp.recon > 0
                    marker = imerode(seg, strel('disk', pp.recon));
                    seg    = logical(imreconstruct(marker, seg));
                    seg(~mask) = false;
                end
            case 3  %% Fermeture linéaire multi-orientations
                seg_c = seg;
                for theta = 0:30:150
                    sc2  = imclose(seg, strel('line', pp.L, theta));
                    sc2(~mask) = false;
                    zone = imdilate(seg, strel('disk', 2));
                    seg_c = seg_c | (sc2 & zone);
                end
                seg = seg_c;
                seg(~mask) = false;
        end
    end
    %% E5 : Érosion masque final
    if pp.erode > 0
        seg = seg & imerode(mask, strel('disk', pp.erode));
    else
        seg = seg & mask;
    end
end

function ov = overlay_seg(img_d, seg, mask)
    ov = repmat(img_d .* double(mask), [1 1 3]);
    s  = double(seg & mask);
    ov(:,:,1) = min(1, ov(:,:,1).*(1-0.7*s) + 0.15*s);
    ov(:,:,2) = min(1, ov(:,:,2).*(1-0.7*s) + 0.95*s);
    ov(:,:,3) = min(1, ov(:,:,3).*(1-0.7*s) + 0.25*s);
    ov(repmat(~mask,[1 1 3])) = 0;
end

function [f1,se,sp,pre,dice,acc] = compute_metrics(seg, mask, gt)
    sm = seg(mask); gm = gt(mask);
    TP = sum(sm &  gm);
    FP = sum(sm & ~gm);
    FN = sum(~sm &  gm);
    TN = sum(~sm & ~gm);
    se   = TP / (TP + FN + eps);
    sp   = TN / (TN + FP + eps);
    pre  = TP / (TP + FP + eps);
    f1   = 2*pre*se / (pre + se + eps);
    dice = 2*TP / (2*TP + FP + FN + eps);
    acc  = (TP + TN) / (TP + TN + FP + FN + eps);
end

function out = normalize_mask(img, mask)
    out = double(img);
    v   = out(mask);
    mn  = min(v); mx = max(v);
    if mx - mn < eps, out(:) = 0; return; end
    out = (out - mn) / (mx - mn);
    out = max(0, min(1, out));
    out(~mask) = 0;
end

function F = compute_frangi(img, p)
    sigmas  = p.ScaleRange(1):p.ScaleRatio:p.ScaleRange(2);
    beta    = 2*p.BetaOne^2;
    c_val   = 2*p.BetaTwo^2;
    [r,col] = size(img);
    AF      = zeros(r, col, numel(sigmas));
    for s = 1:numel(sigmas)
        sig = sigmas(s);
        ksz = 2*ceil(3*sig)+1;
        xv  = -floor(ksz/2):floor(ksz/2);
        [X,Y] = meshgrid(xv, xv);
        Gk  = exp(-(X.^2+Y.^2)/(2*sig^2)); Gk = Gk/sum(Gk(:));
        Gxx = (X.^2/sig^4 - 1/sig^2) .* Gk;
        Gxy = (X.*Y/sig^4) .* Gk;
        Gyy = (Y.^2/sig^4 - 1/sig^2) .* Gk;
        Dxx = sig^2 * conv2(double(img), Gxx, 'same');
        Dxy = sig^2 * conv2(double(img), Gxy, 'same');
        Dyy = sig^2 * conv2(double(img), Gyy, 'same');
        tmp = sqrt((Dxx-Dyy).^2 + 4*Dxy.^2);
        L1  = 0.5*(Dxx+Dyy+tmp);
        L2  = 0.5*(Dxx+Dyy-tmp);
        L2(abs(L2)<eps) = eps;
        Rb  = (L1./L2).^2;
        S2  = L1.^2 + L2.^2;
        If  = exp(-Rb/beta) .* (1-exp(-S2/c_val));
        if p.BlackWhite, If(L2<0)=0; else, If(L2>0)=0; end
        AF(:,:,s) = If;
    end
    F = mat2gray(max(AF,[],3));
end

function mask = load_mask(maskFolder, nom)
    mask = [];
    exts = {'.gif','.png','.bmp','.tif','.jpg'};
    for e = exts
        c = dir(fullfile(maskFolder,[nom,e{1}]));
        if ~isempty(c)
            m = imread(fullfile(maskFolder,c(1).name));
            if size(m,3)==3, m=rgb2gray(m); end
            mask = m>0; return;
        end
    end
    for e = exts
        c = dir(fullfile(maskFolder,[nom,'_mask',e{1}]));
        if ~isempty(c)
            m = imread(fullfile(maskFolder,c(1).name));
            if size(m,3)==3, m=rgb2gray(m); end
            mask = m>0; return;
        end
    end
    num_str = regexp(nom,'^\d+','match');
    if ~isempty(num_str)
        for e = exts
            c = dir(fullfile(maskFolder,[num_str{1},'_training_mask',e{1}]));
            if ~isempty(c)
                m = imread(fullfile(maskFolder,c(1).name));
                if size(m,3)==3, m=rgb2gray(m); end
                mask = m>0; return;
            end
        end
        all_f = dir(fullfile(maskFolder,'*.gif'));
        for k = 1:numel(all_f)
            if contains(all_f(k).name, num_str{1})
                m = imread(fullfile(maskFolder,all_f(k).name));
                if size(m,3)==3, m=rgb2gray(m); end
                mask = m>0; return;
            end
        end
    end
end

function gt = load_gt(gtFolder, nom)
    gt = [];
    exts = {'.gif','.png','.bmp','.tif','.jpg'};
    for e = exts
        c = dir(fullfile(gtFolder,[nom,e{1}]));
        if ~isempty(c)
            g = imread(fullfile(gtFolder,c(1).name));
            if size(g,3)==3, g=rgb2gray(g); end
            gt = g>0; return;
        end
    end
    num_str = regexp(nom,'^\d+','match');
    if ~isempty(num_str)
        c = dir(fullfile(gtFolder,[num_str{1},'_manual1.*']));
        if ~isempty(c)
            g = imread(fullfile(gtFolder,c(1).name));
            if size(g,3)==3, g=rgb2gray(g); end
            gt = g>0; return;
        end
    end
end
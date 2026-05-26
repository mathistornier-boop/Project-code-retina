%% =========================================================================
%% GRID SEARCH — RAYON TOP HAT (White Top Hat sur image inversée)
%% =========================================================================
%%
%% Pipeline :
%%   Image CLAM → inversion (1-img) → White Top Hat (r∈[5,7,10,12,15])
%%   → Score = std(top_hat(mask)) / mean(top_hat(mask))
%%
%% Pas de seuillage, pas de rehausseur — on évalue le Top Hat seul.
%% Le meilleur r est celui qui maximise le contraste de la carte Top Hat.
%%
%% Dossiers attendus :
%%   images_CLAM/    images prétraitées CLAHE→Médian→IllumCorr
%%   mask/           masques FOV DRIVE
%% =========================================================================

clear; clc; close all;

%% =========================================================================
%% DOSSIERS
%% =========================================================================
inputFolder = 'images_CLAM/';
maskFolder  = 'mask/';

%% =========================================================================
%% GRILLE RAYONS
%% =========================================================================
radii   = [5, 7, 10, 12, 15];
N_radii = numel(radii);

%% =========================================================================
%% CHARGEMENT DES IMAGES
%% =========================================================================
extensions = {'*.png','*.jpg','*.bmp','*.tif'};
files = [];
for e = extensions
    files = [files; dir(fullfile(inputFolder, e{1}))];
end
if isempty(files)
    error('Aucune image trouvée dans %s', inputFolder);
end
fprintf('Images trouvées : %d\n\n', numel(files));

%% =========================================================================
%% STOCKAGE
%% =========================================================================
scores_all   = zeros(N_radii, numel(files));
valid_images = false(numel(files), 1);

%% =========================================================================
%% BOUCLE PRINCIPALE
%% =========================================================================
for i = 1:numel(files)

    [~, nom_base, ~] = fileparts(files(i).name);
    nom_original     = regexprep(nom_base, '_CLAM$', '');

    %% --- Chargement ---
    img_raw = imread(fullfile(inputFolder, files(i).name));
    if size(img_raw, 3) == 3, img_raw = img_raw(:,:,1); end
    img_d = double(img_raw) / 255.0;

    %% --- Masque FOV ---
    mask = load_mask(maskFolder, nom_original);
    if isempty(mask)
        fprintf('  [%d] %s — masque manquant, ignoré\n', i, files(i).name);
        continue;
    end
    if ~isequal(size(mask), size(img_d))
        mask = imresize(mask, size(img_d), 'nearest');
    end

    valid_images(i) = true;
    fprintf('[%d/%d] %s\n', i, numel(files), files(i).name);

    %% --- Image inversée ---
    img_inv = 1 - img_d;
    img_inv(~mask) = 0;

    %% --- Test de chaque rayon ---
    for ri = 1:N_radii
        r  = radii(ri);
        se = strel('disk', r);

        %% White Top Hat sur image inversée
        img_th = imtophat(img_inv, se);
        img_th(~mask) = 0;

        %% Score = std / mean sur les pixels du masque
        pv = img_th(mask);
        scores_all(ri, i) = std(pv) / (mean(pv) + eps);

        fprintf('   r=%-2d → score=%.4f\n', r, scores_all(ri, i));
    end
    fprintf('\n');

end

%% =========================================================================
%% RÉSULTATS
%% =========================================================================
idx_valid   = find(valid_images);
n_valid     = numel(idx_valid);
if n_valid == 0, error('Aucune image valide.'); end

scores_mean  = mean(scores_all(:, idx_valid), 2);
scores_std   = std(scores_all(:, idx_valid),  0, 2);

[~, best_ri] = max(scores_mean);
best_r       = radii(best_ri);

%% --- Tableau ---
fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════╗\n');
fprintf('║     GRID SEARCH — RAYON TOP HAT                         ║\n');
fprintf('║     Critère : std / mean  sur carte Top Hat              ║\n');
fprintf('╠══════════════════════════════════════════════════════════╣\n');
fprintf('║  Rayon    │  Score moyen  │  Écart-type                 ║\n');
fprintf('╠══════════════════════════════════════════════════════════╣\n');
for ri = 1:N_radii
    mark = '  ';
    if ri == best_ri, mark = '★ '; end
    fprintf('║ %sr = %-2d px │    %.4f    │    %.4f                 ║\n', ...
        mark, radii(ri), scores_mean(ri), scores_std(ri));
end
fprintf('╚══════════════════════════════════════════════════════════╝\n\n');
fprintf('★  MEILLEUR RAYON : r = %d px\n', best_r);
fprintf('   Score = %.4f ± %.4f\n\n', scores_mean(best_ri), scores_std(best_ri));
fprintf('→ Utiliser r=%d dans comparaison_fusion_seuillage_tophat.m\n\n', best_r);
fprintf('Traitement terminé sur %d image(s).\n', n_valid);

%% =========================================================================
%% FIGURES
%% =========================================================================

labels_x = arrayfun(@(r) sprintf('r=%d', r), radii, 'UniformOutput', false);

%% Figure 1 : Barres scores moyens par rayon
figure('Name','Grid search — Rayon Top Hat', ...
    'Color',[0.07 0.07 0.10], 'Units','normalized', 'Position',[0.05 0.45 0.50 0.45]);
hold on;
for ri = 1:N_radii
    col = [0.30 0.60 0.90];
    if ri == best_ri, col = [1 0.85 0.1]; end
    b = bar(ri, scores_mean(ri));
    b.FaceColor = col; b.EdgeColor = 'none'; b.BarWidth = 0.6;
end
errorbar(1:N_radii, scores_mean, scores_std, 'k.', 'LineWidth', 1.2);
set(gca, 'Color',[0.12 0.12 0.18], 'XColor','w', 'YColor','w', ...
    'XTick',1:N_radii, 'XTickLabel', labels_x, ...
    'FontSize',10, 'GridColor',[1 1 1 0.12]);
ylabel('Score moyen (std/mean)', 'Color','w');
title('Grid search rayon Top Hat — White TH sur image inversée', ...
    'Color','w', 'FontWeight','bold');
grid on; box off;
ylim([0, max(scores_mean)*1.25 + 0.01]);
for ri = 1:N_radii
    text(ri, scores_mean(ri) + max(scores_mean)*0.03, ...
        sprintf('%.4f', scores_mean(ri)), ...
        'Color','w', 'HorizontalAlignment','center', 'FontSize',9);
end

%% Figure 2 : Profil par image
figure('Name','Score Top Hat par image', ...
    'Color',[0.07 0.07 0.10], 'Units','normalized', 'Position',[0.57 0.45 0.40 0.45]);
line_colors = [
    0.30 0.80 0.90;
    1.00 0.85 0.10;
    0.90 0.40 0.40;
    0.50 0.90 0.50;
    0.80 0.50 0.90;
];
hold on;
for ri = 1:N_radii
    plot(scores_all(ri, idx_valid), 'o-', ...
        'Color', line_colors(ri,:), 'LineWidth', 1.5, 'MarkerSize', 5);
end
legend(labels_x, 'TextColor','w', 'Color',[0.12 0.12 0.2], ...
    'EdgeColor','none', 'FontSize',8, 'Location','best');
set(gca, 'Color',[0.12 0.12 0.18], 'XColor','w', 'YColor','w', ...
    'FontSize',9, 'GridColor',[1 1 1 0.12]);
xlabel('Image', 'Color','w');
ylabel('Score (std/mean)', 'Color','w');
title('Profil score Top Hat par image', 'Color','w', 'FontWeight','bold');
grid on; box off;

%% =========================================================================
%% FONCTIONS LOCALES
%% =========================================================================

function mask = load_mask(maskFolder, nom)
    mask = [];
    exts = {'*.gif','*.png','*.bmp','*.tif','*.jpg'};
    for e = exts
        c = dir(fullfile(maskFolder, [nom, e{1}(2:end)]));
        if ~isempty(c)
            m = imread(fullfile(maskFolder, c(1).name));
            if size(m,3)==3, m = rgb2gray(m); end
            mask = m > 0; return;
        end
    end
    c = dir(fullfile(maskFolder, [nom, '_mask.*']));
    if ~isempty(c)
        m = imread(fullfile(maskFolder, c(1).name));
        if size(m,3)==3, m = rgb2gray(m); end
        mask = m > 0;
    end
end

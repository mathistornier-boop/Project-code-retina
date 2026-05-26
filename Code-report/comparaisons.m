%% =========================================================================
%% COMPARAISON DES 10 ORDRES DE FILTRAGE AVEC ÉVALUATION AUTOMATIQUE
%% (Version corrigée - problème de gradient résolu)
%% =========================================================================

clear; clc; close all;

%% --- Dossiers ---
inputFolder  = 'images/';
outputFolder = 'images_comparaison_pretraitement/';
if ~exist(outputFolder, 'dir'), mkdir(outputFolder); end

%% --- Chargement des images ---
extensions = {'*.jpg', '*.png', '*.bmp', '*.tif'};
files = [];
for e = extensions
    files = [files; dir(fullfile(inputFolder, e{1}))];
end
fprintf('Nombre d''images trouvées : %d\n', numel(files));

%% --- PARAMÈTRES OPTIMISÉS ---
sigma_fin = 1.0;
taille_fin = 2*ceil(3*sigma_fin) + 1;
[x_fin, y_fin] = meshgrid(-floor(taille_fin/2):floor(taille_fin/2), ...
                           -floor(taille_fin/2):floor(taille_fin/2));
h_gauss_fin = exp(-(x_fin.^2 + y_fin.^2) / (2 * sigma_fin^2));
h_gauss_fin = h_gauss_fin / sum(h_gauss_fin(:));

sigma_large = 10;
taille_large = 2*ceil(3*sigma_large) + 1;
[x_large, y_large] = meshgrid(-floor(taille_large/2):floor(taille_large/2), ...
                               -floor(taille_large/2):floor(taille_large/2));
h_gauss_large = exp(-(x_large.^2 + y_large.^2) / (2 * sigma_large^2));
h_gauss_large = h_gauss_large / sum(h_gauss_large(:));

medfilt = @(img) medfilt2(img, [3 3]);

block_size_clahe = 96;
clip_limit_clahe = 0.05;

%% --- Initialisation des métriques ---
n_versions = 10;
noms_versions = {
    '1. CLAHE→Gauss→Illum', ...
    '2. CLAHE→Médian→Illum', ...
    '3. Gauss→CLAHE→Illum', ...
    '4. Médian→CLAHE→Illum', ...
    '5. CLAHE→Gauss→Médian→Illum', ...
    '6. Gauss→Médian→CLAHE→Illum', ...
    '7. Gauss→CLAHE→Médian→Illum', ...
    '8. Médian→CLAHE→Gauss→Illum', ...
    '9. Médian→Gauss→CLAHE→Illum', ...
    '10. CLAHE→Médian→Gauss→Illum'
};

% Stockage des métriques pour toutes les images
tous_contrastes = cell(n_versions, 1);
tous_entropies = cell(n_versions, 1);
tous_nettetes = cell(n_versions, 1);
tous_uniformes = cell(n_versions, 1);
tous_scores = cell(n_versions, 1);

for v = 1:n_versions
    tous_contrastes{v} = [];
    tous_entropies{v} = [];
    tous_nettetes{v} = [];
    tous_uniformes{v} = [];
    tous_scores{v} = [];
end

%% =========================================================================
%% BOUCLE PRINCIPALE
%% =========================================================================

for i = 1:numel(files)
    
    filepath = fullfile(inputFolder, files(i).name);
    img = imread(filepath);
    
    % Extraction du canal vert
    if size(img, 3) == 3
        green = img(:, :, 2);
    else
        green = img;
    end
    
    % Création du masque FOV circulaire
    mask = createFOVmask(green);
    
    %% Application des 10 versions
    img_v = cell(1, n_versions);
    
    % V1 : CLAHE → Gauss → Illum
    img_v{1} = claheCirculaire(green, mask, block_size_clahe, clip_limit_clahe);
    img_v{1} = uint8(conv2(double(img_v{1}), h_gauss_fin, 'same'));
    img_v{1} = correctionIllumination(img_v{1}, h_gauss_large, mask);
    
    % V2 : CLAHE → Médian → Illum
    img_v{2} = claheCirculaire(green, mask, block_size_clahe, clip_limit_clahe);
    img_v{2} = medfilt(img_v{2});
    img_v{2} = correctionIllumination(img_v{2}, h_gauss_large, mask);
    
    % V3 : Gauss → CLAHE → Illum
    img_v{3} = uint8(conv2(double(green), h_gauss_fin, 'same'));
    img_v{3} = claheCirculaire(img_v{3}, mask, block_size_clahe, clip_limit_clahe);
    img_v{3} = correctionIllumination(img_v{3}, h_gauss_large, mask);
    
    % V4 : Médian → CLAHE → Illum
    img_v{4} = medfilt(green);
    img_v{4} = claheCirculaire(img_v{4}, mask, block_size_clahe, clip_limit_clahe);
    img_v{4} = correctionIllumination(img_v{4}, h_gauss_large, mask);
    
    % V5 : CLAHE → Gauss → Médian → Illum
    img_v{5} = claheCirculaire(green, mask, block_size_clahe, clip_limit_clahe);
    img_v{5} = uint8(conv2(double(img_v{5}), h_gauss_fin, 'same'));
    img_v{5} = medfilt(img_v{5});
    img_v{5} = correctionIllumination(img_v{5}, h_gauss_large, mask);
    
    % V6 : Gauss → Médian → CLAHE → Illum
    img_v{6} = uint8(conv2(double(green), h_gauss_fin, 'same'));
    img_v{6} = medfilt(img_v{6});
    img_v{6} = claheCirculaire(img_v{6}, mask, block_size_clahe, clip_limit_clahe);
    img_v{6} = correctionIllumination(img_v{6}, h_gauss_large, mask);
    
    % V7 : Gauss → CLAHE → Médian → Illum
    img_v{7} = uint8(conv2(double(green), h_gauss_fin, 'same'));
    img_v{7} = claheCirculaire(img_v{7}, mask, block_size_clahe, clip_limit_clahe);
    img_v{7} = medfilt(img_v{7});
    img_v{7} = correctionIllumination(img_v{7}, h_gauss_large, mask);
    
    % V8 : Médian → CLAHE → Gauss → Illum
    img_v{8} = medfilt(green);
    img_v{8} = claheCirculaire(img_v{8}, mask, block_size_clahe, clip_limit_clahe);
    img_v{8} = uint8(conv2(double(img_v{8}), h_gauss_fin, 'same'));
    img_v{8} = correctionIllumination(img_v{8}, h_gauss_large, mask);
    
    % V9 : Médian → Gauss → CLAHE → Illum
    img_v{9} = medfilt(green);
    img_v{9} = uint8(conv2(double(img_v{9}), h_gauss_fin, 'same'));
    img_v{9} = claheCirculaire(img_v{9}, mask, block_size_clahe, clip_limit_clahe);
    img_v{9} = correctionIllumination(img_v{9}, h_gauss_large, mask);
    
    % V10 : CLAHE → Médian → Gauss → Illum
    img_v{10} = claheCirculaire(green, mask, block_size_clahe, clip_limit_clahe);
    img_v{10} = medfilt(img_v{10});
    img_v{10} = uint8(conv2(double(img_v{10}), h_gauss_fin, 'same'));
    img_v{10} = correctionIllumination(img_v{10}, h_gauss_large, mask);
    
    %% Calcul des métriques pour chaque version
    for v = 1:n_versions
        % CONVERSION EN DOUBLE pour les calculs (CRUCIAL pour gradient)
        img_double = double(img_v{v});
        pixels_valides = img_double(mask);
        
        if length(pixels_valides) > 100
            % Contraste (écart-type normalisé)
            contraste = std(pixels_valides) / (mean(pixels_valides) + eps);
            tous_contrastes{v} = [tous_contrastes{v}, contraste];
            
            % Entropie
            [counts, ~] = histcounts(pixels_valides, 64);
            probs = counts / sum(counts);
            probs(probs == 0) = [];
            entropie = -sum(probs .* log2(probs));
            tous_entropies{v} = [tous_entropies{v}, entropie];
            
            % Netteté (gradient moyen) - CORRECTION : conversion en double
            [Gx, Gy] = gradient(img_double);  % Maintenant img_double est double
            nettete = mean(sqrt(Gx(mask).^2 + Gy(mask).^2));
            tous_nettetes{v} = [tous_nettetes{v}, nettete];
            
            % Uniformité du fond (plus faible = meilleur)
            uniformite = std(pixels_valides);
            tous_uniformes{v} = [tous_uniformes{v}, uniformite];
            
            % Score composite
            score = contraste * entropie * nettete / (uniformite + eps);
            tous_scores{v} = [tous_scores{v}, score];
        end
    end
    
    %% Affichage visuel (optionnel, une image sur 2 pour ne pas surcharger)
    if mod(i, 2) == 1 || i == numel(files)
        figure('Name', sprintf('Comparaison - %s', files(i).name), 'Position', [50 50 1800 900]);
        for v = 1:n_versions
            subplot(2,5,v);
            imshow(img_v{v});
            title(sprintf('%s', noms_versions{v}), 'FontSize', 8);
            xlabel(sprintf('Score: %.2f', tous_scores{v}(end)), 'FontSize', 7);
        end
        sgtitle(sprintf('Comparaison des 10 ordres - %s', files(i).name), 'FontSize', 12);
        drawnow;
    end
    
    fprintf('[%d/%d] Traité : %s\n', i, numel(files), files(i).name);
end

%% =========================================================================
%% ÉVALUATION STATISTIQUE DES 10 VERSIONS
%% =========================================================================

fprintf('\n\n========== ÉVALUATION STATISTIQUE ==========\n\n');

% Calcul des moyennes et écarts-types
moy_contraste = zeros(1, n_versions);
moy_entropie = zeros(1, n_versions);
moy_nettete = zeros(1, n_versions);
moy_uniformite = zeros(1, n_versions);
moy_score = zeros(1, n_versions);
std_score = zeros(1, n_versions);

for v = 1:n_versions
    moy_contraste(v) = mean(tous_contrastes{v});
    moy_entropie(v) = mean(tous_entropies{v});
    moy_nettete(v) = mean(tous_nettetes{v});
    moy_uniformite(v) = mean(tous_uniformes{v});
    moy_score(v) = mean(tous_scores{v});
    std_score(v) = std(tous_scores{v});
end

%% Affichage des résultats détaillés
fprintf('%-30s | %-10s | %-10s | %-10s | %-10s | %-10s\n', ...
    'Méthode', 'Contraste', 'Entropie', 'Netteté', 'Uniformité', 'Score');
fprintf('%s\n', repmat('-', 100, 1));

for v = 1:n_versions
    fprintf('%-30s | %10.4f | %10.4f | %10.2f | %10.2f | %10.4f\n', ...
        noms_versions{v}, ...
        moy_contraste(v), ...
        moy_entropie(v), ...
        moy_nettete(v), ...
        moy_uniformite(v), ...
        moy_score(v));
end

%% Classement final
[~, classement] = sort(moy_score, 'descend');

fprintf('\n========== CLASSEMENT FINAL ==========\n\n');
for r = 1:n_versions
    fprintf('%2d. %s (Score = %.4f ± %.4f)\n', ...
        r, noms_versions{classement(r)}, ...
        moy_score(classement(r)), std_score(classement(r)));
end

%% =========================================================================
%% GRAPHIQUES COMPARATIFS
%% =========================================================================

figure('Position', [50 50 1400 900]);

% Graphique 1 : Scores moyens avec barres d'erreur
subplot(2,3,1);
bar(1:n_versions, moy_score);
hold on;
errorbar(1:n_versions, moy_score, std_score, 'k.', 'LineWidth', 1.5);
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
xlabel('Version'); ylabel('Score moyen');
title('Score composite (↑ = meilleur)');
grid on;

% Graphique 2 : Contraste
subplot(2,3,2);
bar(1:n_versions, moy_contraste);
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
xlabel('Version'); ylabel('Contraste');
title('Contraste (↑ = meilleur)');
grid on;

% Graphique 3 : Entropie
subplot(2,3,3);
bar(1:n_versions, moy_entropie);
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
xlabel('Version'); ylabel('Entropie (bits)');
title('Entropie / information (↑ = meilleur)');
grid on;

% Graphique 4 : Netteté
subplot(2,3,4);
bar(1:n_versions, moy_nettete);
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
xlabel('Version'); ylabel('Gradient moyen');
title('Netteté des contours (↑ = meilleur)');
grid on;

% Graphique 5 : Uniformité (inversée pour comparaison)
subplot(2,3,5);
bar(1:n_versions, 1./moy_uniformite);
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
xlabel('Version'); ylabel('1 / Uniformité');
title('Uniformité du fond (↑ = meilleur)');
grid on;

% Graphique 6 : Heatmap des performances
subplot(2,3,6);
matrice_scores = [moy_contraste; moy_entropie; moy_nettete; 1./moy_uniformite; moy_score];
matrice_scores = matrice_scores ./ max(matrice_scores, [], 2);
imagesc(matrice_scores);
colormap('hot');
colorbar;
set(gca, 'XTick', 1:n_versions, 'XTickLabel', 1:n_versions);
set(gca, 'YTick', 1:5, 'YTickLabel', {'Contraste', 'Entropie', 'Netteté', 'Uniformité', 'Score'});
title('Heatmap des performances (rouge = meilleur)');
for r = 1:5
    for c = 1:n_versions
        text(c, r, sprintf('%.2f', matrice_scores(r,c)), ...
            'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8);
    end
end

sgtitle('Évaluation des 10 pipelines de prétraitement', 'FontSize', 14);

%% =========================================================================
%% RECOMMANDATION FINALE
%% =========================================================================

fprintf('\n========== RECOMMANDATION ==========\n\n');
fprintf('✅ MEILLEUR PIPELINE : %s\n', noms_versions{classement(1)});
fprintf('   Score = %.4f ± %.4f\n', moy_score(classement(1)), std_score(classement(1)));
fprintf('\n📊 TOP 3 :\n');
for r = 1:3
    fprintf('   %d. %s (%.4f)\n', r, noms_versions{classement(r)}, moy_score(classement(r)));
end

% Sauvegarde des résultats
save(fullfile(outputFolder, 'resultats_evaluation.mat'), ...
    'moy_score', 'std_score', 'classement', 'noms_versions', ...
    'moy_contraste', 'moy_entropie', 'moy_nettete', 'moy_uniformite');

fprintf('\n📁 Résultats sauvegardés dans : %s\n', outputFolder);
fprintf('   - resultats_evaluation.mat\n');
fprintf('   - Fichiers images par version\n');


%% =========================================================================
%% FONCTIONS
%% =========================================================================

function mask = createFOVmask(img)
    img_norm = mat2gray(img);
    mask = img_norm > 0.15;
    mask = imfill(mask, 'holes');
    mask = bwareaopen(mask, 5000);
    mask = imclose(mask, strel('disk', 15));
    mask = imfill(mask, 'holes');
end

function img_out = claheCirculaire(img_in, mask, block_size, clip_limit)
    img_out = img_in;
    mediane = median(double(img_in(mask)));
    img_temp = img_in;
    img_temp(~mask) = uint8(mediane);
    
    try
        n_tiles = max(2, round(block_size / 8));
        img_clahe = adapthisteq(img_temp, 'NumTiles', [n_tiles n_tiles], 'ClipLimit', clip_limit);
    catch
        img_clahe = zeros(size(img_temp), 'uint8');
        [rows, cols] = size(img_temp);
        for r = 1:block_size:rows
            for c = 1:block_size:cols
                r_end = min(r + block_size - 1, rows);
                c_end = min(c + block_size - 1, cols);
                block = img_temp(r:r_end, c:c_end);
                [counts, ~] = histcounts(double(block(:)), 0:256);
                clip = clip_limit * numel(block);
                counts = min(counts, clip);
                total_excess = sum(max(0, histcounts(double(block(:)), 0:256) - clip));
                counts = counts + total_excess / 256;
                cdf = cumsum(counts) / sum(counts);
                lut = uint8(255 * cdf);
                img_clahe(r:r_end, c:c_end) = lut(double(block) + 1);
            end
        end
    end
    
    img_clahe(~mask) = 0;
    img_out = img_clahe;
end

function img_corr = correctionIllumination(img_in, h_gauss_large, mask)
    bg = conv2(double(img_in), h_gauss_large, 'same');
    img_corr = double(img_in) - bg;
    pixels_valides = img_corr(mask);
    
    if isempty(pixels_valides)
        gmin = 0; gmax = 255;
    else
        gmin = min(pixels_valides(:));
        gmax = max(pixels_valides(:));
    end
    
    img_corr = uint8(255 * (img_corr - gmin) / (gmax - gmin + eps));
    img_corr(~mask) = 0;
end
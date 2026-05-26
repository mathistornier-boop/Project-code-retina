%% =========================================================================
%% PRÉTRAITEMENT CLAM AVEC SAUVEGARDE DE CHAQUE ÉTAPE INTERMÉDIAIRE
%% Dossiers créés :
%%   images_CanalVert/   → canal vert extrait
%%   images_Masque/      → masque FOV binaire
%%   images_CLAHE/       → après CLAHE circulaire
%%   images_Median/      → après filtre médian
%%   images_CLAM/        → après correction illumination (résultat final)
%% =========================================================================

clear; clc; close all;

%% --- Dossiers ---
inputFolder  = 'images/';
maskFolder   = 'mask/';

dossiers = struct();
dossiers.vert   = 'images_CanalVert/';
dossiers.masque = 'images_Masque/';
dossiers.clahe  = 'images_CLAHE/';
dossiers.median = 'images_Median/';
dossiers.clam   = 'images_CLAM/';

champs = fieldnames(dossiers);
for k = 1:numel(champs)
    d = dossiers.(champs{k});
    if ~exist(d, 'dir'), mkdir(d); end
end

%% --- Chargement des images ---
extensions = {'*.jpg', '*.png', '*.bmp', '*.tif'};
files = [];
for e = extensions
    files = [files; dir(fullfile(inputFolder, e{1}))];
end
fprintf('Nombre d''images trouvées : %d\n', numel(files));
if numel(files) == 0
    error('Aucune image trouvée dans le dossier : %s', inputFolder);
end

%% --- Paramètres ---
sigma_large  = 10;
taille_large = 2*ceil(3*sigma_large) + 1;
[x, y] = meshgrid(-floor(taille_large/2):floor(taille_large/2), ...
                  -floor(taille_large/2):floor(taille_large/2));
h_gauss_large = exp(-(x.^2 + y.^2) / (2 * sigma_large^2));
h_gauss_large = h_gauss_large / sum(h_gauss_large(:));

block_size_clahe = 96;
clip_limit_clahe = 0.05;

%% =========================================================================
%% BOUCLE PRINCIPALE
%% =========================================================================

for i = 1:numel(files)

    filepath = fullfile(inputFolder, files(i).name);
    img = imread(filepath);
    [~, nom_base, ~] = fileparts(files(i).name);

    %% ÉTAPE 0 : Extraction du canal vert
    if size(img, 3) == 3
        green = img(:, :, 2);
    else
        green = img;
    end
    imwrite(green, fullfile(dossiers.vert, sprintf('%s_vert.png', nom_base)));

    %% ÉTAPE 1 : Chargement du masque DRIVE
    mask_extensions = {'*.gif', '*.png', '*.bmp', '*.tif', '*.jpg'};
    mask_file = [];
    for me = mask_extensions
        candidate = dir(fullfile(maskFolder, [nom_base, me{1}(2:end)]));
        if ~isempty(candidate)
            mask_file = candidate(1);
            break;
        end
    end
    if isempty(mask_file)
        candidate = dir(fullfile(maskFolder, [nom_base, '_mask.*']));
        if ~isempty(candidate)
            mask_file = candidate(1);
        end
    end
    if isempty(mask_file)
        warning('Masque introuvable pour %s, image ignorée.', files(i).name);
        continue;
    end

    mask_img = imread(fullfile(maskFolder, mask_file.name));
    if size(mask_img, 3) == 3
        mask_img = rgb2gray(mask_img);
    end
    mask = mask_img > 0;

    if sum(mask(:)) < 100
        warning('Masque trop petit pour %s, image ignorée.', files(i).name);
        continue;
    end

    if ~isequal(size(mask), size(green))
        mask = imresize(mask, size(green), 'nearest');
    end

    % Sauvegarde masque (converti en uint8 pour l'affichage : 0 ou 255)
    imwrite(uint8(mask) * 255, fullfile(dossiers.masque, sprintf('%s_masque.png', nom_base)));

    %% ÉTAPE 2 : CLAHE circulaire
    img_clahe = claheCirculaire(green, mask, block_size_clahe, clip_limit_clahe);
    imwrite(img_clahe, fullfile(dossiers.clahe, sprintf('%s_CLAHE.png', nom_base)));

    %% ÉTAPE 3 : Filtre médian
    img_median = medfilt2(img_clahe, [3 3]);
    imwrite(img_median, fullfile(dossiers.median, sprintf('%s_Median.png', nom_base)));

    %% ÉTAPE 4 : Correction illumination (résultat final CLAM)
    img_clam = correctionIllumination(img_median, h_gauss_large, mask);
    imwrite(img_clam, fullfile(dossiers.clam, sprintf('%s_CLAM.png', nom_base)));

    fprintf('[%d/%d] Traité : %s\n', i, numel(files), files(i).name);
end

fprintf('\nTerminé. Étapes sauvegardées dans :\n');
for k = 1:numel(champs)
    fprintf('  %s\n', dossiers.(champs{k}));
end

%% =========================================================================
%% FONCTIONS LOCALES
%% =========================================================================

function img_out = claheCirculaire(img_in, mask, block_size, clip_limit)
    mediane = median(double(img_in(mask)));
    img_temp = img_in;
    img_temp(~mask) = uint8(mediane);
    n_tiles = max(2, min(8, round(size(img_in, 1) / block_size)));
    img_clahe = adapthisteq(img_temp, ...
        'NumTiles',    [n_tiles n_tiles], ...
        'ClipLimit',   clip_limit, ...
        'Distribution','uniform');
    img_clahe(~mask) = 0;
    img_out = img_clahe;
end

function img_corr = correctionIllumination(img_in, h_gauss_large, mask)
    img_double = double(img_in);
    bg = conv2(img_double, h_gauss_large, 'same');
    img_corr = img_double - bg;
    pixels_valides = img_corr(mask);
    if isempty(pixels_valides)
        img_corr = uint8(zeros(size(img_in)));
        return;
    end
    gmin = min(pixels_valides);
    gmax = max(pixels_valides);
    plage = gmax - gmin;
    if plage < 1
        img_corr = uint8(128 * ones(size(img_in)));
        img_corr(~mask) = 0;
        return;
    end
    img_corr = uint8(255 * (img_corr - gmin) / plage);
    img_corr(~mask) = 0;
end
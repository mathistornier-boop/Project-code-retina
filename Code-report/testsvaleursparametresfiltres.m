%% OPTIMISATION DES PARAMÈTRES

% Plages de test
sigmas_fin = [1, 1.5, 2, 2.5, 3];
sigmas_large = [10, 15, 20, 25, 30];
tailles_median = [3, 5, 7];
tailles_bloc_clahe = [32, 48, 64, 96];
clips_clahe = [0.01, 0.02, 0.03, 0.05];

% Prendre une image de référence
img_ref = imread(fullfile(inputFolder, files(1).name));
if size(img_ref,3)==3, green = img_ref(:,:,2); else green = img_ref; end
mask = createFOVmask(green);

% Test sur le sigma fin
figure('Position', [100 100 1200 500]);
for s = 1:length(sigmas_fin)
    [x,y] = meshgrid(-2:2, -2:2);
    h = exp(-(x.^2 + y.^2) / (2*sigmas_fin(s)^2));
    h = h / sum(h(:));
    img_filtree = uint8(conv2(double(green), h, 'same'));
    
    subplot(1,length(sigmas_fin),s);
    imshow(img_filtree);
    title(sprintf('sigma = %.1f', sigmas_fin(s)));
    xlabel(sprintf('Contraste = %.3f', computeContraste(img_filtree, mask)));
end
sgtitle('Effet du sigma du filtre gaussien fin');

% Test sur la taille du médian
figure('Position', [100 100 1200 500]);
for t = 1:length(tailles_median)
    img_filtree = medfilt2(green, [tailles_median(t), tailles_median(t)]);
    
    subplot(1,length(tailles_median),t);
    imshow(img_filtree);
    title(sprintf('Médian %dx%d', tailles_median(t), tailles_median(t)));
    xlabel(sprintf('Contraste = %.3f', computeContraste(img_filtree, mask)));
end
sgtitle('Effet de la taille du filtre médian');

% Test sur sigma large
figure('Position', [100 100 1500 500]);
for s = 1:length(sigmas_large)
    [x,y] = meshgrid(-25:25, -25:25);
    h = exp(-(x.^2 + y.^2) / (2*sigmas_large(s)^2));
    h = h / sum(h(:));
    bg = conv2(double(green), h, 'same');
    img_corr = uint8(255 * mat2gray(double(green) - bg));
    
    subplot(1,length(sigmas_large),s);
    imshow(img_corr);
    title(sprintf('sigma large = %d', sigmas_large(s)));
    xlabel(sprintf('Uniformité = %.1f', std(double(img_corr(mask)))));
end
sgtitle('Effet du sigma du filtre gaussien large (correction illumination)');

% Fonction utilitaire
function C = computeContraste(img, mask)
    img_d = double(img);
    valides = img_d(mask);
    C = std(valides) / (mean(valides) + eps);
end
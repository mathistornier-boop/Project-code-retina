%% =========================================================================
%% VISUELS TOP 5 — Rehausseurs × Seuillages optimaux
%% =========================================================================
%%
%% Génère une figure par combinaison (5 figures) montrant :
%%   Col 1 : Image CLAM
%%   Col 2 : Carte rehaussement (colormap hot)
%%   Col 3 : Segmentation brute (seuillage optimal sans post-traitement)
%%   Col 4 : Overlay segmentation (vert)
%%   Col 5 : TP/FP/FN vs Ground Truth
%%
%% Combinaisons affichées (issues de pipelinev5_nopp) :
%%   R5  DoG          × S5 Hyst grille  [Tlow=0.04 Thigh=0.35]
%%   R6  Hessien MS   × S2 Percentile   [p=84]
%%   R1  Frangi brut  × S2 Percentile   [p=84]
%%   R2  Frangi^0.5   × S2 Percentile   [p=84]
%%   R9  F×(1+G+D)    × S2 Percentile   [p=84]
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
%% PARAMÈTRES FILTRES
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
%% TOP 5 COMBINAISONS
%% =========================================================================
top5 = {
    'R1  Frangi brut',  1, 'S2 Percentile p=84',    2, struct('type',2,'p',84);
    'R2  Frangi^0.5',   2, 'S2 Percentile p=84',    2, struct('type',2,'p',84);
    'R5  DoG',          5, 'S5 Hyst grille',         5, struct('type',5,'tl',0.04,'th',0.35);
    'R6  Hessien MS',   6, 'S2 Percentile p=84',    2, struct('type',2,'p',84);
    'R9  F×(1+G+D)',    9, 'S2 Percentile p=84',    2, struct('type',2,'p',84);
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
F_all     = cell(numel(files),1);
Fs_all    = cell(numel(files),1);
G_all     = cell(numel(files),1);
D_all     = cell(numel(files),1);
DoG_all   = cell(numel(files),1);
H_all     = cell(numel(files),1);
valid_idx = [];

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

    F   = compute_frangi(img_th,frangi_p);
    F   = normalize_mask(F,mask); F(~mask)=0;
    Fs  = F.^0.5; Fs=normalize_mask(Fs,mask); Fs(~mask)=0;
    G   = compute_gabor(img_th,mask,gabor_kernels);
    G   = normalize_mask(G,mask); G(~mask)=0;
    D   = compute_ddfb(img_th,mask,ddfb_kernels);
    D   = normalize_mask(D,mask); D(~mask)=0;
    DoG = compute_dog(img_th,mask,dog_p);
    DoG = normalize_mask(DoG,mask); DoG(~mask)=0;
    H   = compute_hessian_ms(img_th,mask,hess_p);
    H   = normalize_mask(H,mask); H(~mask)=0;

    F_all{i}=F; Fs_all{i}=Fs; G_all{i}=G;
    D_all{i}=D; DoG_all{i}=DoG; H_all{i}=H;
    mask_all{i}=mask; gt_all{i}=gt; img_all{i}=img_d;
    valid_idx(end+1)=i;
    fprintf('  [%d/%d] %s\n',i,numel(files),files(i).name);
end
fprintf('\n');

%% =========================================================================
%% IDENTIFICATION DE LA MEILLEURE IMAGE (F1 brut R1 × Percentile)
%% =========================================================================
%% On utilise R1 × Percentile p=84 pour choisir la meilleure image
enh_ref = cell(numel(files),1);
for ii = 1:numel(valid_idx)
    i = valid_idx(ii);
    enh_ref{i} = normalize_mask(F_all{i}, mask_all{i});
    enh_ref{i}(~mask_all{i}) = 0;
end

f1_ref = zeros(numel(valid_idx),1);
for ii = 1:numel(valid_idx)
    i   = valid_idx(ii);
    pv  = enh_ref{i}(mask_all{i});
    t   = prctile(pv,84);
    seg = enh_ref{i} >= t; seg(~mask_all{i})=false;
    [f,~,~,~,~,~] = compute_metrics(seg,mask_all{i},gt_all{i});
    f1_ref(ii) = f;
end
[~,best_ii] = max(f1_ref);
best_i = valid_idx(best_ii);
[~,nom_best,~] = fileparts(files(best_i).name);
fprintf('Meilleure image : %s (F1 R1×Perc = %.4f)\n\n', nom_best, f1_ref(best_ii));

%% Créer dossier de sortie
out_dir = 'figures_top5';
if ~exist(out_dir,'dir'), mkdir(out_dir); end

fprintf('=== GÉNÉRATION FIGURES ===\n');

for k = 1:size(top5,1)
    nom_rehaus = top5{k,1};
    ri         = top5{k,2};
    nom_seuil  = top5{k,3};
    sp         = top5{k,5};

    %% Carte rehaussement
    img_d = img_all{best_i};
    mask  = mask_all{best_i};
    gt    = gt_all{best_i};

    enh = compute_rehaus(ri, F_all{best_i}, Fs_all{best_i}, G_all{best_i}, ...
                         D_all{best_i}, DoG_all{best_i}, H_all{best_i}, mask);

    %% Segmentation brute
    seg = apply_seuillage(sp, enh, mask, morpho_r, se_h);

    %% Métriques
    [f1,se,~,pre,dice,~] = compute_metrics(seg,mask,gt);

    %% Overlays
    ov  = overlay_seg(img_d, seg, mask);
    TP  = seg &  gt;
    FP  = seg & ~gt;
    FN  = ~seg &  gt;
    cmp = zeros(size(gt,1),size(gt,2),3);
    cmp(:,:,1) = double(FP);
    cmp(:,:,2) = double(TP);
    cmp(:,:,3) = double(FN);

    ig = mat2gray(img_d); ig(~mask)=0;
    enh_disp = enh; enh_disp(~mask)=0;
    bin = uint8(seg & mask)*255;

    %% Nom de base pour les fichiers
    nom_r = strrep(strtrim(nom_rehaus),' ','_');
    nom_r = strrep(nom_r,'×','x');
    nom_r = strrep(nom_r,'(',''); nom_r = strrep(nom_r,')','');

    %% ── Images à sauvegarder ────────────────────────────────────────────
    panels = {
        repmat(ig,[1 1 3]),   sprintf('%02d_%s_01_CLAM.png',           k, nom_r);
        enh_disp,             sprintf('%02d_%s_02_rehaussement.png',    k, nom_r);
        repmat(mat2gray(double(seg)),1,1,3), sprintf('%02d_%s_03_seg_brute.png', k, nom_r);
        ov,                   sprintf('%02d_%s_04_overlay.png',         k, nom_r);
        cmp,                  sprintf('%02d_%s_05_TPFPFN.png',          k, nom_r);
        repmat(mat2gray(double(gt)),1,1,3), sprintf('%02d_%s_06_ground_truth.png', k, nom_r);
    };

    titres_p = {
        '1. Image CLAM';
        sprintf('2. Carte %s', nom_rehaus);
        sprintf('3. Seg. brute — %s', nom_seuil);
        sprintf('4. Overlay  F1=%.4f  Dice=%.4f', f1, dice);
        '5. TP / FP / FN';
        '6. Ground Truth';
    };

    cmaps_p = {'gray','hot','gray','','','gray'};

    for p = 1:size(panels,1)
        img_p = panels{p,1};
        fname = fullfile(out_dir, panels{p,2});

        %% Version brute sans décoration
        if size(img_p,3)==1
            imwrite(im2uint8(mat2gray(img_p)), fname);
        else
            imwrite(im2uint8(img_p), fname);
        end

        %% Version avec titre
        fname_t = strrep(fname,'.png','_titled.png');
        fig_tmp = figure('Visible','off','Color',[0.08 0.08 0.12],...
            'Units','pixels','Position',[0 0 600 520]);
        ax = axes(fig_tmp);
        if strcmp(cmaps_p{p},'hot')
            imshow(img_p,'Parent',ax); colormap(ax,hot);
        else
            imshow(img_p,'Parent',ax);
        end
        title(ax, titres_p{p}, 'Color','w','FontSize',11,'FontWeight','bold');
        set(ax,'XColor','none','YColor','none');
        xlabel(ax, sprintf('%s  |  %s × %s', nom_best, nom_rehaus, nom_seuil),...
            'Color',[0.6 0.6 0.6],'FontSize',8);
        exportgraphics(fig_tmp, fname_t, 'Resolution',150);
        close(fig_tmp);
    end

    fprintf('  [%d/5] %s × %s  F1=%.4f  → %d PNG sauvegardés\n',...
        k, nom_rehaus, nom_seuil, f1, size(panels,1)*2);
end

fprintf('\nToutes les figures sauvegardées dans : %s/\n', out_dir);
fprintf('Figures générées sur image : %s\n', nom_best);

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

function seg = apply_seuillage(sp, enh, mask, mr, se_h)
    switch sp.type
        case 1
            pv = enh(mask); t = graythresh(pv);
            seg = seg_thresh(enh,mask,t,mr);
        case 2
            pv = enh(mask); t = prctile(pv,sp.p);
            seg = seg_thresh(enh,mask,t,mr);
        case 3
            seg = sauvola_seg(enh,mask,sp.win,sp.k,mr);
        case 4
            seg = gmm_seg(enh,mask,sp.n,sp.reg,mr);
        case 5
            seg = hyst_seg(enh,mask,sp.tl,sp.th,se_h,mr);
        case 6
            seg = hyst_seg(enh,mask,sp.tl,sp.th,se_h,mr);
    end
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
    thresh=lm.*(1+k*(ls/R-1));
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
        case 5,  raw=DoG;
        case 6,  raw=H;
        case 9,  raw=F.*(1+G+D);
        otherwise, raw=F;
    end
    enh=normalize_mask(raw,mask); enh(~mask)=0;
end

function out = normalize_mask(img,mask)
    out=double(img); v=out(mask); mn=min(v); mx=max(v);
    if mx-mn<eps, out(:)=0; return; end
    out=(out-mn)/(mx-mn); out=max(0,min(1,out)); out(~mask)=0;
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
            xr=xg*cos(theta)+yg*sin(theta); yr=-xg*sin(theta)+yg*cos(theta); %#ok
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
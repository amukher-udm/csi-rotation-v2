function [best, line] = score(y, c, me, un, nTrain, ang)
%score Share explained when unmeasured angles UN are predicted from measured angles ME.
%   Y noisy input, C truth: angles x tones x locations. The first NTRAIN locations
%   give the statistics of the best linear predictor, the rest are scored.
tr = 1:nTrain;  te = nTrain+1:size(y, 3);
flat = @(x, i, l) reshape(permute(x(i, :, l), [1 2 3]), numel(i), []);
mu = mean(c(:, :, tr), [1 3]);
yc = y - mu;  cc = c - mu;
X = flat(yc, me, tr);  D = flat(cc, un, tr);  W = D*X'/(X*X' + 1e-9*trace(X*X')*eye(numel(me)));
Xt = flat(yc, me, te);  Dt = flat(cc, un, te);
sst = sum(Dt.^2, 'all');
best = 1 - sum((Dt - W*Xt).^2, 'all')/sst;
line = 1 - sum((Dt - interp1(ang(me), Xt, ang(un))).^2, 'all')/sst;
end

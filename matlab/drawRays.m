function R = drawRays(M, raysPerCluster)
%drawRays One random receiver location: rays with departure angle, delay tap and gains.
%   Every (cluster, tap) pair gets RAYSPERCLUSTER rays with Laplacian departure
%   angles and complex Gaussian gains. The whole room is turned by a random
%   angle, so no direction is special. GV couples vertical transmit
%   polarization to the receiver, GH horizontal (weaker, independent).

[c, t] = find(M.clusterPow > 0);
n = numel(c)*raysPerCluster;
c = repelem(c(:), raysPerCluster);
t = repelem(t(:), raysPerCluster);
u = rand(n, 1);
s = M.sigma(c).';
w = 1 - exp(-sqrt(2)*180./s);                       % truncate at +-180 degrees
x = -s/sqrt(2).*log(1 - u.*w).*sign(randn(n, 1));
p = M.clusterPow(sub2ind(size(M.clusterPow), c, t))/raysPerCluster;
cg = @(k) (randn(k, 1) + 1i*randn(k, 1))/sqrt(2);

R.az = M.aod(c).' + x;
R.tap = t;
R.gv = sqrt(p).*cg(n);
R.gh = sqrt(p).*cg(n);
if M.losPow > 0
    R.az(end+1, 1) = M.losAod;
    R.tap(end+1, 1) = 1;
    R.gv(end+1, 1) = sqrt(M.losPow)*exp(2i*pi*rand);
    R.gh(end+1, 1) = 0;                             % the direct path keeps its polarization
end
R.az = deg2rad(R.az + 360*rand);
end

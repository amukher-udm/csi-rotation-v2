function M = tgnRotationModel(name, los)
%tgnRotationModel Cluster table of a TGn delay profile, for ray-based rotation studies.
%   M = tgnRotationModel(NAME, LOS) returns the 10 ns tap delays, the power of
%   each cluster in each tap, and the departure angle and angular spread of
%   each cluster for NAME 'Model-B', 'Model-C' or 'Model-D'. LOS true adds the
%   Rician component of the first tap (K factor of the profile, fixed at 45
%   degrees departure as in the standard).
%
%   The numbers are those of IEEE 802.11-03/940r4 as used by wlanTGnChannel.
%   wlanTGnChannel itself has no antenna pattern or orientation, which is why
%   the same clusters are redrawn here as individual rays.

I = -Inf;
switch name
    case 'Model-B'
        M.delay = (0:10:80)*1e-9;
        M.clusterDb = [0 -5.4287 -10.8574 -16.2860 -21.7147 I I I I; ...
                       I I -3.2042 -6.3063 -9.4084 -12.5105 -15.6126 -18.7147 -21.8168];
        M.aod = [225.1084 106.5545];  M.as = [14.4490 25.4311];  M.kDb = 0;
    case 'Model-C'
        M.delay = [0:10:90 110 140 170 200]*1e-9;
        M.clusterDb = [0 -2.1715 -4.3429 -6.5144 -8.6859 -10.8574 -13.0288 -15.2003 -17.3718 -19.5433 I I I I; ...
                       I I I I I I -5.0288 -7.2003 -9.3718 -11.5433 -13.7147 -15.8862 -18.0577 -20.2291];
        M.aod = [13.5312 56.4329];  M.as = [24.7897 22.5729];  M.kDb = 0;
    case 'Model-D'
        M.delay = [0:10:90 110 140 170 200 240 290 340 390]*1e-9;
        M.clusterDb = [0 -0.9 -1.7 -2.6 -3.5 -4.3 -5.2 -6.1 -6.9 -7.8 -9.0712 -11.1991 -13.7954 -16.3918 -19.3710 -23.2017 I I; ...
                       I I I I I I I I I I -6.6756 -9.5729 -12.1754 -14.7779 -17.4358 -21.9928 -25.5807 I; ...
                       I I I I I I I I I I I I I I -18.8433 -23.2381 -25.2463 -26.7];
        M.aod = [332.1027 49.3840 275.9769];  M.as = [27.4412 32.1430 36.8825];  M.kDb = 3;
    otherwise
        error('tgnRotationModel:name', 'Unknown profile %s', name);
end
M.clusterPow = 10.^(M.clusterDb/10);
M.clusterPow = M.clusterPow/sum(M.clusterPow, 'all');
M.losPow = 0;
if los
    M.losPow = sum(M.clusterPow(:, 1))*10^(M.kDb/10);
end
M.losAod = 45;
% Laplacian scale whose spread, truncated at +-180 degrees, equals the tabulated spread
M.sigma = arrayfun(@(s) fzero(@(x) truncatedSpread(x) - s, [s, 3*s]), M.as);
end

function s = truncatedSpread(sigma)
x = linspace(0, 180, 20001);
p = exp(-sqrt(2)*x/sigma);
s = sqrt(trapz(x, x.^2.*p)/trapz(x, p));
end

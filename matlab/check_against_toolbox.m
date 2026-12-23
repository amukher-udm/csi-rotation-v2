% Check the ray model against wlanTGnChannel: per-tap power, frequency correlation and
% transmit-side spatial correlation (which tests the departure angles and spreads).
here = fileparts(mfilename('fullpath'));
rng(1);
fc = 5.19e9;  lambda = 299792458/fc;  nReal = 4000;
names = {'Model-B', 'Model-C', 'Model-D'};
out = struct;
for m = 1:3
    M = tgnRotationModel(names{m}, false);
    nTap = numel(M.delay);
    ch = wlanTGnChannel('SampleRate', 40e6, 'DelayProfile', names{m}, 'CarrierFrequency', fc, ...
        'TransmitReceiveDistance', 20, 'NumTransmitAntennas', 4, 'TransmitAntennaSpacing', 0.5, ...
        'ChannelFiltering', false, 'NumSamples', 1, 'FluorescentEffect', false, 'NormalizePathGains', true, ...
        'RandomStream', 'Global stream');
    G = zeros(nReal, nTap, 4);
    for r = 1:nReal
        G(r, :, :) = reshape(ch(), 1, nTap, 4);
        reset(ch);
    end
    Q = zeros(nReal, nTap, 4);
    pos = (0:3)*0.5*lambda;
    for r = 1:nReal
        [R.az, R.tap, g] = fixedRoom(M, 40);
        for a = 1:4
            Q(r, :, a) = accumarray(R.tap, g.*exp(2i*pi/lambda*pos(a)*sin(R.az)), [nTap 1]).';
        end
    end
    single = sum(M.clusterPow > 0, 1) == 1;
    pT = squeeze(mean(abs(G(:, :, 1)).^2, 1));  pR = squeeze(mean(abs(Q(:, :, 1)).^2, 1));
    cT = tapCorr(G);  cR = tapCorr(Q);
    fr = 0:0.3125e6:40e6;
    rhoT = abs((pT/sum(pT))*exp(-2i*pi*M.delay(:)*fr));  rhoR = abs((pR/sum(pR))*exp(-2i*pi*M.delay(:)*fr));
    rmsd = @(p) sqrt(sum(p/sum(p).*M.delay.^2) - sum(p/sum(p).*M.delay)^2)*1e9;
    key = strrep(names{m}, '-', '');
    out.(key) = struct('rms_delay_toolbox_ns', rmsd(pT), 'rms_delay_rays_ns', rmsd(pR), ...
        'max_freq_corr_difference', max(abs(rhoT - rhoR)), ...
        'mean_spatial_corr_difference_single_cluster_taps', mean(abs(cT(single, :) - cR(single, :)), 'all'), ...
        'max_spatial_corr_difference_single_cluster_taps', max(abs(cT(single, :) - cR(single, :)), [], 'all'), ...
        'mean_spatial_corr_difference_all_taps', mean(abs(cT - cR), 'all'), ...
        'spatial_corr_first_tap_toolbox', cT(1, :), 'spatial_corr_first_tap_rays', cR(1, :));
end
txt = jsonencode(out, 'PrettyPrint', true);
disp(txt);
fid = fopen(fullfile(here, '..', 'results', 'RS_toolbox_check.json'), 'w');  fwrite(fid, txt);  fclose(fid);

function c = tapCorr(G)
% magnitude of the correlation between antenna 1 and antennas 2..4, per tap
c = zeros(size(G, 2), 3);
for a = 2:4
    x = G(:, :, 1);  y = G(:, :, a);
    c(:, a-1) = abs(mean(x.*conj(y), 1)./sqrt(mean(abs(x).^2, 1).*mean(abs(y).^2, 1))).';
end
end

function [az, tap, g] = fixedRoom(M, n)
% as drawRays, without the random turn of the room, so angles match the toolbox
M.losPow = 0;
[c, t] = find(M.clusterPow > 0);
c = repelem(c(:), n);  tap = repelem(t(:), n);  s = M.sigma(c).';
w = 1 - exp(-sqrt(2)*180./s);
x = -s/sqrt(2).*log(1 - rand(size(s)).*w).*sign(randn(size(s)));
az = deg2rad(M.aod(c).' + x);
g = sqrt(M.clusterPow(sub2ind(size(M.clusterPow), c, tap))/n).*(randn(size(s)) + 1i*randn(size(s)))/sqrt(2);
end

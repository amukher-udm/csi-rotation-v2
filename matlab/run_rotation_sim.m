% RS: how predictable is the CSI while an antenna turns, on TGn models B, C and D?
%
% Fixed before the first run:
%   Quantity    amplitude of the 114 HT40 tones at each angle, 5 degree grid. "Shape" is the amplitude
%               scaled to unit mean power at each angle, which removes the overall level.
%   Window      120 degrees of travel for every antenna (stick: 30 to 150, as in the captures).
%   Prediction  measure every D degrees (noisy), predict all other grid angles (noise-free truth).
%               Methods: straight line, and the best linear predictor with statistics learned on
%               separate simulated locations (an upper limit for linear methods).
%   Score       share explained = 1 - error / error of the average profile of all locations.
%   Reading     works well >= 0.8, works partly >= 0.5, does not work < 0.5.
%   Noise       25 dB below the location's mean received power, after averaging packets.
here = fileparts(mfilename('fullpath'));  addpath(here);
nTrain = 300;  nTest = 200;  nRays = 40;  snrDb = 25;
step = [10 15 20 30 40 60];  grid5 = 0:5:120;
tones = setdiff(-58:58, -1:1);                      % HT40 occupied tones
freq = tones*312.5e3;
fcs = [2.437e9 5.19e9];  models = {'Model-B', 'Model-C', 'Model-D'};
panel = @(o) struct('kind', 'panel', 'offset', o, 'hpbw', 66, 'backDb', -20);
stick = @(o, pat) struct('kind', 'stick', 'offset', o, 'xpdDb', 6, 'pattern', pat);
ants = {'panel_centred', panel(0.009); 'panel_5cm_off', panel(0.05); 'panel_10cm_off', panel(0.10); ...
        'stick_wiper', stick(0.09, true); 'stick_wiper_movement_only', stick(0.09, false); 'stick_wiper_tilt_only', stick(0, true)};
rows = {};  curves = struct;
for f = 1:2
    for m = 1:3
        for los = [false true]
            M = tgnRotationModel(models{m}, los);
            nLoc = nTrain + nTest;  nA = size(ants, 1);
            C = zeros(numel(grid5), numel(tones), nLoc, nA, 'single');  Y = C;
            parfor i = 1:nLoc
                s = RandStream('Threefry', 'Seed', 1000*m + 100*los + f);  s.Substream = i;  RandStream.setGlobalStream(s);
                R = drawRays(M, nRays);
                c = zeros(numel(grid5), numel(tones), nA, 'single');  y = c;
                for a = 1:nA
                    H = antennaResponse(R, M, ants{a, 2}, 30 + grid5, freq, fcs(f));
                    sg = sqrt(mean(abs(H).^2, 'all')*10^(-snrDb/10)/2);
                    c(:, :, a) = abs(H);  y(:, :, a) = abs(H + sg*(randn(size(H)) + 1i*randn(size(H))));
                end
                C(:, :, i, :) = c;  Y(:, :, i, :) = y;
            end
            for a = 1:nA
                shape = @(x) x./sqrt(mean(x.^2, 2));
                ct = double(shape(C(:, :, :, a)));  yn = double(shape(Y(:, :, :, a)));
                lv = double(20*log10(sqrt(mean(C(:, :, :, a).^2, 2))));  ly = double(20*log10(sqrt(mean(Y(:, :, :, a).^2, 2))));
                % correlation of the shape against the angle between two positions
                mu = mean(ct, [1 3]);  Z = ct - mu;  v = mean(Z.^2, 'all');
                rho = arrayfun(@(k) mean(Z(1:end-k, :, :).*Z(1+k:end, :, :), 'all')/v, 0:numel(grid5)-1);
                j = find(rho < 0.5, 1);
                if isempty(j), coh = NaN; else, coh = interp1(rho(j-1:j), grid5(j-1:j), 0.5); end
                % same distance measure as the capture study: 1 - cos^2 between amplitude curves
                nm = @(p, q) 1 - sum(p.*q, 2).^2./(sum(p.^2, 2).*sum(q.^2, 2));
                d30 = median(nm(ct(1:end-6, :, :), ct(7:end, :, :)), 'all');  dL = median(nm(ct, circshift(ct, 1, 3)), 'all');
                rec = struct('band_ghz', fcs(f)/1e9, 'model', models{m}, 'los', los, 'antenna', ants{a, 1}, 'coherence_angle_deg', coh, ...
                    'change_30deg_over_other_location', d30/dL, 'level_range_db', median(max(lv, [], 1) - min(lv, [], 1), 'all'));
                for q = 1:numel(step)
                    me = 1:step(q)/5:numel(grid5);  un = setdiff(1:numel(grid5), me);
                    [rec.(sprintf('shape_best_%d', step(q))), rec.(sprintf('shape_line_%d', step(q)))] = score(yn, ct, me, un, nTrain, grid5);
                    [rec.(sprintf('level_best_%d', step(q))), rec.(sprintf('level_line_%d', step(q)))] = score(ly - mean(ly(me, :, :), 1), lv - mean(ly(me, :, :), 1), me, un, nTrain, grid5);
                end
                rows{end+1} = rec; %#ok<SAGROW>
                curves.(matlab.lang.makeValidName(sprintf('%s_%d_%d_%s', models{m}, los, f, ants{a, 1}))) = rho;
            end
            fprintf('%s los=%d %.2f GHz done\n', models{m}, los, fcs(f)/1e9);
        end
    end
end
T = struct2table([rows{:}]);
writetable(T, fullfile(here, '..', 'results', 'RS_rotation_sim.csv'));
fid = fopen(fullfile(here, '..', 'results', 'RS_correlation_curves.json'), 'w');
fwrite(fid, jsonencode(struct('angle_deg', grid5, 'curves', curves)));  fclose(fid);

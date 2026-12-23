% Sensitivity of the 5.19 GHz result to assumptions the TGn models and the listing do not fix.
here = fileparts(mfilename('fullpath'));  addpath(here);
nTrain = 300;  nTest = 200;  step = [10 15 20 30 40 60];  grid5 = 0:5:120;
freq = setdiff(-58:58, -1:1)*312.5e3;  fc = 5.19e9;  models = {'Model-B', 'Model-C', 'Model-D'};
P = @(o, h, b) struct('kind', 'panel', 'offset', o, 'hpbw', h, 'backDb', b);
S = struct('kind', 'stick', 'offset', 0.09, 'xpdDb', 6, 'pattern', true);
% name, antenna, SNR (dB), elevation spread (degrees)
cases = {'panel_base', P(.009, 66, -20), 25, 0; 'panel_2cm_off', P(.02, 66, -20), 25, 0; 'panel_3cm_off', P(.03, 66, -20), 25, 0; ...
    'panel_beam_40deg', P(.009, 40, -20), 25, 0; 'panel_back_lobe_10dB', P(.009, 66, -10), 25, 0; 'panel_snr_15dB', P(.009, 66, -20), 15, 0; ...
    'stick_base', S, 25, 0; 'stick_elevation_10deg', S, 25, 10; 'stick_elevation_20deg', S, 25, 20; 'stick_snr_15dB', S, 15, 0};
rows = {};
for m = 1:3
    M = tgnRotationModel(models{m}, false);
    for a = 1:size(cases, 1)
        [~, ant, snrDb, elSpread] = cases{a, :};
        C = zeros(numel(grid5), numel(freq), nTrain + nTest);  Y = C;
        parfor i = 1:nTrain + nTest
            s = RandStream('Threefry', 'Seed', 5000 + m);  s.Substream = i;  RandStream.setGlobalStream(s);
            R = drawRays(M, 40);
            R.el = deg2rad(-elSpread/sqrt(2)*log(1 - rand(size(R.az))*0.999).*sign(randn(size(R.az))));
            H = antennaResponse(R, M, ant, 30 + grid5, freq, fc);
            sg = sqrt(mean(abs(H).^2, 'all')*10^(-snrDb/10)/2);
            C(:, :, i) = abs(H);  Y(:, :, i) = abs(H + sg*(randn(size(H)) + 1i*randn(size(H))));
        end
        c = C./sqrt(mean(C.^2, 2));  y = Y./sqrt(mean(Y.^2, 2));
        Z = c - mean(c, [1 3]);  v = mean(Z.^2, 'all');
        nm = @(p, q) 1 - sum(p.*q, 2).^2./(sum(p.^2, 2).*sum(q.^2, 2));
        rec = struct('model', models{m}, 'case', cases{a, 1}, 'corr_30deg', mean(Z(1:end-6, :, :).*Z(7:end, :, :), 'all')/v, ...
            'change_30deg_over_other_location', median(nm(c(1:end-6, :, :), c(7:end, :, :)), 'all')/median(nm(c, circshift(c, 1, 3)), 'all'));
        for q = step
            me = 1:q/5:numel(grid5);
            [rec.(sprintf('shape_best_%d', q)), rec.(sprintf('shape_line_%d', q))] = score(y, c, me, setdiff(1:numel(grid5), me), nTrain, grid5);
        end
        rows{end+1} = rec; %#ok<SAGROW>
    end
end
T = struct2table([rows{:}]);
writetable(T, fullfile(here, '..', 'results', 'RS_sensitivity.csv'));
G = groupsummary(T, 'case', 'mean', vartype('numeric'));
disp(G(:, [1 3 4 5 6 9 11 13]));  disp(G(:, [1 7 9 11 13 15]));

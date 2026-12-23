function H = antennaResponse(R, M, ant, angleDeg, freq, fc)
%antennaResponse CSI (angles x tones) of one location while the antenna turns.
%   ant.kind 'panel': upright directional panel spun about a vertical axis.
%       ant.offset is the distance of its phase centre in front of the axis (m),
%       ant.hpbw its beamwidth (degrees), ant.backDb its back lobe level (dB).
%   ant.kind 'stick': dipole-like stick swung from side to side like a wiper,
%       90 degrees = upright. ant.offset is the distance from the hinge to its
%       centre (m), ant.xpdDb the cross-polarization ratio of reflected paths,
%       ant.pattern false keeps an upright stick's pattern (movement only).
%   The TGn models define azimuth only, so all paths are horizontal unless R.el is set.

k = 2*pi*fc/299792458;
phi = deg2rad(angleDeg(:));
az = R.az(:).';
switch ant.kind
    case 'panel'
        d = phi - az;
        n = log(0.5)/(2*log((1 + cosd(ant.hpbw/2))/2));
        g = ((1 + cos(d))/2).^n + 10^(ant.backDb/20)*((1 - cos(d))/2).^n;
        W = g.*exp(1i*k*ant.offset*cos(d)).*R.gv(:).';
    case 'stick'
        el = zeros(size(az));
        if isfield(R, 'el'), el = R.el(:).'; end     % optional elevation, sensitivity check only
        move = exp(1i*k*ant.offset*(cos(phi).*cos(az).*cos(el) + sin(phi).*sin(el)));
        if ant.pattern
            W = move.*(sin(phi).*R.gv(:).' + cos(phi).*sin(az).*10^(-ant.xpdDb/20).*R.gh(:).');
        else
            W = move.*R.gv(:).';
        end
end
nTap = numel(M.delay);
S = sparse(1:numel(R.tap), R.tap, 1, numel(R.tap), nTap);
H = (W*S)*exp(-2i*pi*M.delay(:)*freq(:).');
end

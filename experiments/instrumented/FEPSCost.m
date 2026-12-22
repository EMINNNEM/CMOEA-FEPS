classdef FEPSCost < ALGORITHM
    methods
        function main(Algorithm,Problem)
            [alpha,beta] = Algorithm.ParameterSet(0.3,0.05);
            tr=zeros(ceil(Problem.maxFE/Problem.N)+100,22);
            Ns = floor(Problem.N/3);
            Population = Problem.Initialization();
            a1 = 0.95;
            a2 = beta;   % [SENS] beta, default 0.05
            EP  = Population(1:ceil(Problem.N/2));
            DP  = [];
            MP = Population;
            Offspring = Population;
            zmin      = min(Population.objs,[],1);
            ideal_points = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);
            nadir_points = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);

            ideal_points2 = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);
            nadir_points2 = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);

            VR = 1;
            VR2 = 1;

            gen = 1;
            last_gen = 20;
            FR = sum(sum(max(MP.cons,0),2)==0)/length(MP); %FEA的可行解比例
            CR = 0;
            a = 0.1;
            b = 0.2;
            c = 1;
            size = Problem.N;
            vec_size = [];
            score =0;

            while Algorithm.NotTerminated(MP)
                before=Problem.FE; total=tic; h=tic;

                ideal_points(gen,:) = min(MP.objs,[],1);
                nadir_points(gen,:) = max(MP.objs,[],1);

                ideal_points2(gen,:) = min(EP.objs,[],1);
                nadir_points2(gen,:) = max(EP.objs,[],1);

                fb=toc(h); h=tic; zmin = min(zmin, min(Offspring.objs, [], 1) - 1e-6);

                dp=toc(h); h=tic; FR = sum(sum(max(MP.cons,0),2)==0)/length(MP);  %更新FR
                sizePrev = size; logTerm = NaN; tempRaw = NaN; temp = NaN; stallFlag = NaN;
                if gen > last_gen
                    VR = calc_maxchange(ideal_points,nadir_points,gen,last_gen);
                    VR2 = calc_maxchange(ideal_points2,nadir_points2,gen,last_gen);

                    logTerm = log2((1+CR)*(1+VR2)/(1+FR/2));  % [LOG-ONLY]
                    tempRaw = ceil(size*logTerm*c);            % [LOG-ONLY] 夹取前目标规模
                    temp = tempRaw;

                    if temp < 5
                        temp = 5;
                    elseif temp > Problem.N
                        temp = Problem.N;
                    end
                    size = ceil((1-alpha)*size+alpha*temp);   % [SENS] alpha, default 0.3

                    if VR2 < a2 && VR < a2
                        c = 1 - Problem.FE/Problem.maxFE;  % [LOG-ONLY] stallFlag
                        stallFlag = 1;
                    else
                        c = c+0.1;                         % [LOG-ONLY] stallFlag
                        stallFlag = 0;
                    end
                end

                fb=fb+toc(h);
                h=tic; [MP,mc,md]=costMP(MP,Offspring,Problem.N); mp=toc(h);
                h=tic; [DP,dr]=costDP(DP,Offspring,zmin,Ns); dp=dp+toc(h);
                h=tic; UPop_Off=Offspring(1:size);
                CR=sum(ismember(MP.objs,UPop_Off.objs,"rows"))/length(EP); fb=fb+toc(h);
                h=tic; [EP,ec,ed]=costEP(EP,Offspring,size); ep=toc(h);
                h=tic; [Offspring,e,d,m,de]=costOff(Problem,EP,DP,MP); off=toc(h);
                elapsed=toc(total);
                tr(gen,:)=[before Problem.FE size length(EP) length(DP) FR de e d m mc md dr ec ed elapsed fb mp dp ep off length(Offspring)];
                if Problem.FE>=Problem.maxFE
                    Algorithm.metric.trace=tr(1:gen,:);
                end
                gen=gen+1;
            end
        end
    end
end
function VR = calc_maxchange(ideal_points,nadir_points,gen,last_gen)
    delta_value = 1e-6 * ones(1,size(ideal_points,2));
    rz = abs((ideal_points(gen,:) - ideal_points(gen - last_gen + 1,:)) ./ max(ideal_points(gen-last_gen+1,:),delta_value));
    nrz = abs((nadir_points(gen,:) - nadir_points(gen - last_gen + 1,:)) ./ max(nadir_points(gen-last_gen + 1,:),delta_value));
    VR = max([rz,nrz]);
end

# published fuzzy clustering packages, true K: Rscript rf.R indir outfile part parts
suppressMessages({library(fclust);library(ppclust);library(mclust);library(jsonlite);library(parallel)})
a<-commandArgs(TRUE);F<-list.files(a[1],full.names=TRUE);F<-F[order(file.size(F))];cores<-as.integer(a[3])
M<-list(
 "FKM"=function(X,K)FKM(X,K,RS=5,maxit=300)$clus[,1],
 "FKM.ent"=function(X,K)FKM.ent(X,K,RS=5,maxit=300)$clus[,1],
 "FKM.pf"=function(X,K)FKM.pf(X,K,RS=5,maxit=300)$clus[,1],
 "FKM.noise"=function(X,K)FKM.noise(X,K,RS=5,maxit=300)$U)
job<-function(j){f<-F[j$f];Z<-as.matrix(read.csv(f,header=FALSE));y<-Z[,1];X<-Z[,-1,drop=FALSE];K<-length(unique(y));set.seed(1);n<-names(M)[j$m]
 t<-system.time(r<-try({setTimeLimit(elapsed=200,transient=TRUE);suppressWarnings(M[[n]](X,K))},silent=TRUE))[3];setTimeLimit()
 o<-list(set=sub(".csv","",basename(f)),m=n,ari=NA,k=NA,t=unname(t));if(inherits(r,"try-error"))o$err<-substr(as.character(r),1,150) else {if(is.matrix(r))r<-max.col(r);o$ari<-adjustedRandIndex(r,y);o$k<-length(unique(r))}
 cat(toJSON(o,auto_unbox=TRUE,digits=6),"\n",file=a[2],append=TRUE);NULL}
J<-list();for(f in seq_along(F))for(m in seq_along(M))J[[length(J)+1]]<-list(f=f,m=m)
invisible(mclapply(J,job,mc.cores=cores,mc.preschedule=FALSE))
